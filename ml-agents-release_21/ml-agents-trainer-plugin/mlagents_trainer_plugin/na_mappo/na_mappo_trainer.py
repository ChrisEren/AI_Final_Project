# Unity ML-Agents Toolkit
# ML-Agents Learning (NA_MAPPO with shared critic and group rewards)

from collections import defaultdict
from typing import cast, Dict, Union, Any, Type
import numpy as np
from mlagents_envs.side_channel.stats_side_channel import StatsAggregationMethod
from mlagents_envs.logging_util import get_logger
from mlagents_envs.base_env import BehaviorSpec
from mlagents.trainers.buffer import BufferKey, RewardSignalUtil
from mlagents.trainers.trainer.on_policy_trainer import OnPolicyTrainer
from mlagents.trainers.trainer.trainer_utils import lambda_return
from mlagents.trainers.policy import Policy
from mlagents.trainers.policy.torch_policy import TorchPolicy
from mlagents_trainer_plugin.na_mappo.na_mappo_optimizer import TorchNA_MAPPOOptimizer, NA_MAPPOSettings
from mlagents.trainers.trajectory import Trajectory
from mlagents.trainers.behavior_id_utils import BehaviorIdentifiers
from mlagents.trainers.settings import TrainerSettings
from mlagents.trainers.torch_entities.networks import SimpleActor

logger = get_logger(__name__)
TRAINER_NAME = "na_mappo"

class NA_MAPPOTrainer(OnPolicyTrainer):
    def __init__(
        self,
        behavior_name: str,
        reward_buff_cap: int,
        trainer_settings: TrainerSettings,
        training: bool,
        load: bool,
        seed: int,
        artifact_path: str,
    ):
        super().__init__(
            behavior_name,
            reward_buff_cap,
            trainer_settings,
            training,
            load,
            seed,
            artifact_path,
        )
        self.hyperparameters: NA_MAPPOSettings = cast(
            NA_MAPPOSettings, self.trainer_settings.hyperparameters
        )
        self.seed = seed
        self.policy: TorchPolicy = None
        self.optimizer: TorchNA_MAPPOOptimizer = None
        
        # Initialize collected rewards dictionary with all reward types
        self.collected_rewards = {
            "environment": defaultdict(float),
            "group": defaultdict(float),
        }

    def _process_trajectory(self, trajectory: Trajectory) -> None:
        """
        Process trajectory with reward signals and advantages computation.
        """
        super()._process_trajectory(trajectory)
        agent_id = trajectory.agent_id
        
        agent_buffer_trajectory = trajectory.to_agentbuffer()
        
        # Update normalization
        if self.is_training:
            self.policy.actor.update_normalization(agent_buffer_trajectory)
            self.optimizer.critic.update_normalization(agent_buffer_trajectory)

        # Get value estimates
        value_estimates, value_next, value_memories = self.optimizer.get_trajectory_value_estimates(
            agent_buffer_trajectory,
            trajectory.next_obs,
            trajectory.done_reached and not trajectory.interrupted,
            agent_id=agent_id,
        )

        if value_memories is not None:
            agent_buffer_trajectory[BufferKey.CRITIC_MEMORY].set(value_memories)

        # Process each reward signal
        for name, v in value_estimates.items():
            agent_buffer_trajectory[RewardSignalUtil.value_estimates_key(name)].extend(v)
            if name in self.optimizer.reward_signals:
                self._stats_reporter.add_stat(
                    f"Policy/{name} Value Estimate",
                    np.mean(v)
                )

        # Update collected rewards
        self.collected_rewards["environment"][agent_id] += np.sum(
            agent_buffer_trajectory[BufferKey.ENVIRONMENT_REWARDS]
        )
        self.collected_rewards["group"][agent_id] += np.sum(
            agent_buffer_trajectory[BufferKey.GROUP_REWARD]
        )

        # Process reward signals
        for name, reward_signal in self.optimizer.reward_signals.items():
            evaluate_result = reward_signal.evaluate(agent_buffer_trajectory) * reward_signal.strength
            agent_buffer_trajectory[RewardSignalUtil.rewards_key(name)].extend(evaluate_result)
            self.collected_rewards[name][agent_id] += np.sum(evaluate_result)

            # Compute lambda returns and advantages
            local_rewards = agent_buffer_trajectory[RewardSignalUtil.rewards_key(name)].get_batch()
            local_value_estimates = agent_buffer_trajectory[RewardSignalUtil.value_estimates_key(name)].get_batch()

            lambd_returns = lambda_return(
                r=local_rewards,
                value_estimates=local_value_estimates,
                gamma=reward_signal.gamma,
                lambd=self.hyperparameters.lambd,
                value_next=value_next[name],
            )

            advantage = lambd_returns - local_value_estimates
            agent_buffer_trajectory[RewardSignalUtil.returns_key(name)].set(lambd_returns)
            agent_buffer_trajectory[RewardSignalUtil.advantage_key(name)].set(advantage)

        # Set global advantages
        if self.optimizer.reward_signals:
            mean_advantages = np.mean([
                agent_buffer_trajectory[RewardSignalUtil.advantage_key(name)].get_batch()
                for name in self.optimizer.reward_signals
            ], axis=0)
        else:
            mean_advantages = np.zeros_like(agent_buffer_trajectory[BufferKey.GROUP_REWARD].get_batch())
            
        agent_buffer_trajectory[BufferKey.ADVANTAGES].set(mean_advantages)
        self._append_to_update_buffer(agent_buffer_trajectory)

        if trajectory.done_reached:
            self._update_end_episode_stats(agent_id, self.optimizer)

    def _is_ready_update(self):
        """
        Checks if the trainer is ready to update the model.
        """
        size_of_buffer = self.update_buffer.num_experiences
        return size_of_buffer > self.hyperparameters.buffer_size

    def create_policy(
        self, parsed_behavior_id: BehaviorIdentifiers, behavior_spec: BehaviorSpec
    ) -> TorchPolicy:
        """
        Creates a policy for NA_MAPPO.
        """
        actor_cls: Type[SimpleActor] = SimpleActor
        actor_kwargs: Dict[str, Any] = {
            "conditional_sigma": False,
            "tanh_squash": False,
        }
        policy = TorchPolicy(
            self.seed,
            behavior_spec,
            self.trainer_settings.network_settings,
            actor_cls,
            actor_kwargs,
        )
        return policy

    def create_optimizer(self) -> TorchNA_MAPPOOptimizer:
        """
        Creates the optimizer for NA_MAPPO.
        """
        return TorchNA_MAPPOOptimizer(self.policy, self.trainer_settings)

    def get_policy(self, name_behavior_id: str) -> Policy:
        """
        Gets the policy associated with the behavior ID.
        """
        return self.policy

    @staticmethod
    def get_settings_type():
        return NA_MAPPOSettings

    @staticmethod
    def get_trainer_name() -> str:
        return TRAINER_NAME


def get_type_and_setting():
    """
    Registers the NA_MAPPO trainer type and settings.
    """
    return {NA_MAPPOTrainer.get_trainer_name(): NA_MAPPOTrainer}, {
        NA_MAPPOTrainer.get_trainer_name(): NA_MAPPOTrainer.get_settings_type()
    }
