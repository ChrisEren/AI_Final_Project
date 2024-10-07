from typing import Dict, List, Tuple
import attr
import numpy as np
import torch
import torch.nn as nn
from mlagents.torch_utils import default_device
from mlagents.trainers.optimizer.torch_optimizer import TorchOptimizer
from mlagents.trainers.buffer import AgentBuffer, BufferKey
from mlagents.trainers.settings import TrainerSettings
from mlagents.trainers.torch_entities.networks import ValueNetwork
from mlagents.trainers.torch_entities.components.reward_providers import RewardProvider
from mlagents.trainers.torch_entities.utils import ModelUtils
from mlagents.trainers.trajectory import ObsUtil

@attr.s(auto_attribs=True)
class MAPPOSettings:
    batch_size: int = 2048
    buffer_size: int = 20480
    learning_rate: float = 3.0e-4
    epsilon: float = 0.2
    lambda_gae: float = 0.95
    gamma: float = 0.99
    num_epoch: int = 3
    learning_rate_schedule: str = "linear"
    beta: float = 5.0e-3
    num_layers: int = 2
    hidden_units: int = 256
    vis_encode_type: str = "simple"
    update_interval: int = 2000

class CentralizedCritic(nn.Module):
    def __init__(self, state_size: int, action_size: int, hidden_size: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_size + action_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )

    def forward(self, states, actions):
        x = torch.cat([states, actions], dim=-1)
        return self.network(x)

class TorchMAPPOOptimizer(TorchOptimizer):
    def __init__(self, policy: TorchPolicy, trainer_settings: TrainerSettings, team_size: int):
        super().__init__(policy, trainer_settings)
        self.hyperparameters: MAPPOSettings = trainer_settings.hyperparameters
        self.team_size = team_size
        
        state_size = sum(policy.behavior_spec.observation_shapes[0])
        action_size = policy.behavior_spec.action_spec.continuous_size
        
        self.critic = CentralizedCritic(state_size * team_size, action_size * team_size, self.hyperparameters.hidden_units)
        self.critic.to(default_device())
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.hyperparameters.learning_rate)

    def compute_value_estimates(self, all_obs: List[torch.Tensor], all_actions: List[torch.Tensor]) -> torch.Tensor:
        states = torch.cat(all_obs, dim=-1)
        actions = torch.cat(all_actions, dim=-1)
        return self.critic(states, actions)

    def compute_advantages_and_returns(
        self, buffer: AgentBuffer, value_estimates: torch.Tensor, 
        next_obs: List[np.ndarray], done: bool
    ) -> Tuple[np.ndarray, np.ndarray]:
        rewards = buffer[BufferKey.ENVIRONMENT_REWARDS]
        next_value = self.compute_value_estimates(
            [torch.from_numpy(obs).to(default_device()) for obs in next_obs], 
            [torch.zeros(1, self.policy.behavior_spec.action_spec.continuous_size).to(default_device()) 
             for _ in range(self.team_size)]
        )
        
        advantages = self._compute_gae(rewards, value_estimates, next_value, done)
        returns = advantages + value_estimates.cpu().numpy()
        return advantages, returns

    def _compute_gae(self, rewards: List[float], values: torch.Tensor, next_value: torch.Tensor, done: bool) -> np.ndarray:
        gae = 0
        advantages = []
        for step in reversed(range(len(rewards))):
            if step == len(rewards) - 1:
                next_value = 0 if done else next_value.item()
            else:
                next_value = values[step + 1].item()
            
            delta = rewards[step] + self.hyperparameters.gamma * next_value - values[step].item()
            gae = delta + self.hyperparameters.gamma * self.hyperparameters.lambda_gae * gae
            advantages.insert(0, gae)
        
        return np.array(advantages)

    def update(self, update_buffer: AgentBuffer) -> None:
        for _ in range(self.hyperparameters.num_epoch):
            self._update_critic(update_buffer)
            self._update_policy(self.policy, update_buffer)

    def _update_critic(self, update_buffer: AgentBuffer) -> None:
        all_obs = update_buffer[BufferKey.OBSERVATION]
        all_actions = update_buffer[BufferKey.ACTION]
        returns = update_buffer[BufferKey.DISCOUNTED_RETURNS]

        value_estimates = self.compute_value_estimates(all_obs, all_actions)
        value_loss = nn.functional.mse_loss(value_estimates, torch.tensor(returns).to(default_device()))

        self.critic_optimizer.zero_grad()
        value_loss.backward()
        self.critic_optimizer.step()

    def _update_policy(self, policy: TorchPolicy, update_buffer: AgentBuffer) -> None:
        obs = update_buffer[BufferKey.OBSERVATION]
        actions = update_buffer[BufferKey.ACTION]
        old_log_probs = update_buffer[BufferKey.ACTION_LOG_PROBS]
        advantages = update_buffer[BufferKey.ADVANTAGES]

        new_log_probs, entropy = policy.evaluate_actions(obs, actions)

        ratio = torch.exp(new_log_probs - old_log_probs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.hyperparameters.epsilon, 1.0 + self.hyperparameters.epsilon) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        entropy_loss = -entropy.mean()

        total_loss = policy_loss + self.hyperparameters.beta * entropy_loss

        policy.optimizer.zero_grad()
        total_loss.backward()
        policy.optimizer.step()

    def get_modules(self):
        modules = {
            "Optimizer:critic": self.critic,
            "Optimizer:policy": self.policy.actor
        }
        for reward_provider in self.reward_signals.values():
            modules.update(reward_provider.get_modules())
        return modules