from typing import Dict, cast, List, Tuple, Optional, Any
from collections import defaultdict
import attr

import numpy as np
from mlagents.torch_utils import torch, default_device
from mlagents.trainers.buffer import (
    AgentBuffer,
    BufferKey,
    RewardSignalUtil,
    AgentBufferField,
)
from mlagents_envs.timers import timed
from mlagents_envs.base_env import ObservationSpec, ActionSpec, BehaviorSpec
from mlagents.trainers.policy.torch_policy import TorchPolicy
from mlagents.trainers.optimizer.torch_optimizer import TorchOptimizer
from mlagents.trainers.settings import (
    TrainerSettings,
    NetworkSettings,
    OnPolicyHyperparamSettings,
    ScheduleType,
    RewardSignalSettings,
)
from mlagents.trainers.torch_entities.networks import ValueNetwork
from mlagents.trainers.torch_entities.agent_action import AgentAction
from mlagents.trainers.torch_entities.action_log_probs import ActionLogProbs
from mlagents.trainers.torch_entities.utils import ModelUtils
from mlagents.trainers.trajectory import ObsUtil

from mlagents_envs.logging_util import get_logger

logger = get_logger(__name__)

def create_reward_signals(
    reward_signal_configs: Dict[str, RewardSignalSettings],
    behavior_spec: BehaviorSpec,
    network_settings: NetworkSettings,
    device: torch.device = default_device(),
) -> Dict[str, Any]:
    """
    Create reward signals, ensuring only valid signals are returned.
    """
    # 初始化信號字典
    reward_signals = {}
    
    # 如果需要支持 extrinsic 信號，創建對應實例
    if "extrinsic" in reward_signal_configs:
        from mlagents.trainers.reward_signal.extrinsic_reward_provider import ExtrinsicRewardProvider
        reward_signals["extrinsic"] = ExtrinsicRewardProvider(
            reward_signal_configs["extrinsic"], behavior_spec, network_settings, device
        )

    # 可以在此處擴展其他信號類型的邏輯
    # if "custom_signal" in reward_signal_configs:
    #     reward_signals["custom_signal"] = CustomRewardProvider(...)

    return reward_signals

@attr.s(auto_attribs=True)
class NA_MAPPOSettings(OnPolicyHyperparamSettings):
    beta: float = 0.005
    epsilon: float = 0.2
    lambd: float = 0.95
    num_epoch: int = 3
    learning_rate_schedule: ScheduleType = ScheduleType.LINEAR
    beta_schedule: ScheduleType = ScheduleType.LINEAR
    epsilon_schedule: ScheduleType = ScheduleType.LINEAR
    gamma: float = 0.95
    use_recurrent: bool = False
    shared_critic: bool = True  # Enable shared critic network
    max_grad_norm: float = 0.5
    value_loss_coef: float = 0.5

class TorchNA_MAPPOOptimizer(TorchOptimizer):
    def __init__(self, policy: TorchPolicy, trainer_settings: TrainerSettings):
        """
        Initializes the optimizer with a shared Critic using ValueNetwork.
        """
        super().__init__(policy, trainer_settings)
        self.hyperparameters: NA_MAPPOSettings = cast(
            NA_MAPPOSettings, trainer_settings.hyperparameters
        )

        # Initialize reward signals using policy's network settings instead of reward_spec
        self.reward_signals = {
            name: signal
            for name, signal in create_reward_signals(
                trainer_settings.reward_signals,
                policy.behavior_spec,
                trainer_settings.network_settings,
                default_device(),
            ).items()
            if signal is not None
        }

        # Create shared critic network
        self._critic = ValueNetwork(
            stream_names=["value"],
            observation_specs=policy.behavior_spec.observation_specs,
            network_settings=trainer_settings.network_settings,
        )
        self._critic.to(default_device())

        # Rest of the initialization code remains the same...
        params = list(self.policy.actor.parameters()) + list(self._critic.parameters())
        
        self.optimizer = torch.optim.Adam(
            params, lr=self.trainer_settings.hyperparameters.learning_rate
        )

        self.decay_learning_rate = ModelUtils.DecayedValue(
            self.hyperparameters.learning_rate_schedule,
            self.hyperparameters.learning_rate,
            1e-10,
            self.trainer_settings.max_steps,
        )
        self.decay_epsilon = ModelUtils.DecayedValue(
            self.hyperparameters.epsilon_schedule,
            self.hyperparameters.epsilon,
            0.1,
            self.trainer_settings.max_steps,
        )
        self.decay_beta = ModelUtils.DecayedValue(
            self.hyperparameters.beta_schedule,
            self.hyperparameters.beta,
            1e-5,
            self.trainer_settings.max_steps,
        )

        self.value_memory_dict: Dict[str, torch.Tensor] = {}
        self.stats_name_to_update_name = {
            "Losses/Value Loss": "value_loss",
            "Losses/Policy Loss": "policy_loss",
        }

    @property
    def critic(self):
        return self._critic

    @timed
    def update(self, batch: AgentBuffer, num_sequences: int) -> Dict[str, float]:
        """
        Performs a training update on the shared Critic and actor.
        """
        # 獲取衰減參數
        decay_lr = self.decay_learning_rate.get_value(self.policy.get_current_step())
        decay_eps = self.decay_epsilon.get_value(self.policy.get_current_step())
        decay_bet = self.decay_beta.get_value(self.policy.get_current_step())

        returns = {}
        old_values = {}
        for name in self.reward_signals:
            old_values[name] = ModelUtils.list_to_tensor(
                batch[RewardSignalUtil.value_estimates_key(name)]
            )
            returns[name] = ModelUtils.list_to_tensor(
                batch[RewardSignalUtil.returns_key(name)]
            )

        current_obs = ObsUtil.from_buffer(
            batch, len(self.policy.behavior_spec.observation_specs)
        )
        current_obs = [ModelUtils.list_to_tensor(obs) for obs in current_obs]

        act_masks = ModelUtils.list_to_tensor(batch[BufferKey.ACTION_MASK])
        actions = AgentAction.from_buffer(batch)

        memories = None
        if self.policy.use_recurrent:
            memories = [
                ModelUtils.list_to_tensor(batch[BufferKey.MEMORY][i])
                for i in range(0, len(batch[BufferKey.MEMORY]), self.policy.sequence_length)
            ]
            if len(memories) > 0:
                memories = torch.stack(memories).unsqueeze(0)

        run_out = self.policy.actor.get_stats(
            current_obs,
            actions,
            masks=act_masks,
            memories=memories,
            sequence_length=self.policy.sequence_length,
        )

        log_probs = run_out["log_probs"]
        entropy = run_out["entropy"]

        # 獲取 Critic 的值估計
        value_memories = None
        if self.policy.use_recurrent:
            value_memories = [
                ModelUtils.list_to_tensor(batch[BufferKey.CRITIC_MEMORY][i])
                for i in range(
                    0, len(batch[BufferKey.CRITIC_MEMORY]), self.policy.sequence_length
                )
            ]
            if len(value_memories) > 0:
                value_memories = torch.stack(value_memories).unsqueeze(0)

        values, _ = self.critic(
            current_obs,
            memories=value_memories,
            sequence_length=self.policy.sequence_length,
        )
        # 提取 value stream
        values = values["value"].view(-1)

        old_log_probs = ActionLogProbs.from_buffer(batch).flatten()
        log_probs = log_probs.flatten()
        loss_masks = ModelUtils.list_to_tensor(batch[BufferKey.MASKS], dtype=torch.bool)

        advantages = ModelUtils.list_to_tensor(batch[BufferKey.ADVANTAGES]).flatten()

        # 計算價值損失
        value_targets = returns["Extrinsic"].view(-1)
        value_loss = 0.5 * torch.mean((values - value_targets) ** 2)

        # 計算策略損失
        ratio = torch.exp(log_probs - old_log_probs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - decay_eps, 1.0 + decay_eps) * advantages
        policy_loss = -torch.mean(torch.min(surr1, surr2))

        # 計算熵損失
        entropy_loss = -torch.mean(entropy)

        # 總損失
        loss = (
            policy_loss
            + self.hyperparameters.value_loss_coef * value_loss
            + decay_bet * entropy_loss
        )

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(
            self.policy.actor.parameters(), self.hyperparameters.max_grad_norm
        )
        torch.nn.utils.clip_grad_norm_(
            self.critic.parameters(), self.hyperparameters.max_grad_norm
        )

        # 更新學習率
        ModelUtils.update_learning_rate(self.optimizer, decay_lr)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        update_stats = {
            "Losses/Policy Loss": policy_loss.item(),
            "Losses/Value Loss": value_loss.item(),
            "Policy/Learning Rate": decay_lr,
            "Policy/Epsilon": decay_eps,
            "Policy/Beta": decay_bet,
            "Policy/Entropy": entropy.mean().item(),
        }

        return update_stats

    def get_modules(self):
        modules = {"Optimizer:adam": self.optimizer, "Optimizer:critic": self._critic}
        for reward_name, reward_provider in self.reward_signals.items():
            if reward_provider is not None:  # 避免對 None 調用方法
                modules.update(reward_provider.get_modules())
        return modules


    def get_trajectory_value_estimates(
        self,
        batch: AgentBuffer,
        next_obs: List[np.ndarray],
        done: bool,
        agent_id: str = "",
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], Optional[AgentBufferField]]:
        """
        Get value estimates for a trajectory.
        """
        current_obs = ObsUtil.from_buffer(
            batch, len(self.policy.behavior_spec.observation_specs)
        )
        current_obs = [ModelUtils.list_to_tensor(obs) for obs in current_obs]

        next_obs = [ModelUtils.list_to_tensor(obs) for obs in next_obs]
        next_obs = [obs.unsqueeze(0) for obs in next_obs]

        if agent_id in self.value_memory_dict:
            _init_value_mem = self.value_memory_dict[agent_id]
        else:
            _init_value_mem = (
                torch.zeros((1, 1, self.critic.memory_size), device=default_device())
                if self.policy.use_recurrent
                else None
            )

        value_memories: Optional[AgentBufferField] = None

        with torch.no_grad():
            if self.policy.use_recurrent:
                value_estimates, value_memories, next_value_mem = self._evaluate_by_sequence(
                    current_obs, _init_value_mem
                )
            else:
                value_estimates, next_value_mem = self.critic(
                    current_obs, memories=_init_value_mem, sequence_length=batch.num_experiences
                )

        self.value_memory_dict[agent_id] = next_value_mem

        next_values, _ = self.critic(
            next_obs, memories=next_value_mem, sequence_length=1
        )

        # Map value estimates to reward signals
        value_estimates_dict = {}
        next_value_estimates = {}
        
        for reward_name in self.reward_signals.keys():
            value_estimates_dict[reward_name] = value_estimates["value"].detach().cpu().numpy()
            next_value_estimates[reward_name] = next_values["value"].view(-1).detach().cpu().numpy()

            if done:
                if not self.reward_signals[reward_name].ignore_done:
                    next_value_estimates[reward_name][0] = 0.0

        return value_estimates_dict, next_value_estimates, value_memories

    def _evaluate_by_sequence(
        self,
        obs: List[torch.Tensor],
        initial_memory: torch.Tensor,
    ) -> Tuple[
        Dict[str, torch.Tensor],
        AgentBufferField,
        torch.Tensor,
    ]:
        """
        Evaluates a trajectory sequence-by-sequence, assembling the result.
        """
        num_experiences = obs[0].shape[0]
        all_value_memories = AgentBufferField()

        # When using LSTM, we need to divide the trajectory into sequences of equal length.
        leftover_seq_len = num_experiences % self.policy.sequence_length

        all_values: Dict[str, List[torch.Tensor]] = defaultdict(list)
        _mem = initial_memory

        # Evaluate sequences
        for seq_num in range(num_experiences // self.policy.sequence_length):
            start = seq_num * self.policy.sequence_length
            end = (seq_num + 1) * self.policy.sequence_length

            seq_obs = [o[start:end] for o in obs]

            for _ in range(self.policy.sequence_length):
                all_value_memories.append(ModelUtils.to_numpy(_mem.squeeze()))

            values, _mem = self.critic(
                seq_obs, memories=_mem, sequence_length=self.policy.sequence_length
            )
            for name, val in values.items():
                all_values[name].append(val)

        # Evaluate leftover sequence
        if leftover_seq_len > 0:
            seq_obs = [o[-leftover_seq_len:] for o in obs]

            for _ in range(leftover_seq_len):
                all_value_memories.append(ModelUtils.to_numpy(_mem.squeeze()))

            values, _mem = self.critic(
                seq_obs, memories=_mem, sequence_length=leftover_seq_len
            )
            for name, val in values.items():
                all_values[name].append(val)

        # Concatenate values
        all_value_tensors = {
            name: torch.cat(value_list, dim=0)
            for name, value_list in all_values.items()
        }
        next_memory = _mem

        return all_value_tensors, all_value_memories, next_memory
