from typing import Dict, cast
import numpy as np
from mlagents.trainers.trainer.rl_trainer import RLTrainer
from mlagents.trainers.buffer import BufferKey, RewardSignalUtil
from mlagents.trainers.policy.torch_policy import TorchPolicy
from mlagents.trainers.trajectory import Trajectory
from mlagents.trainers.behavior_id_utils import BehaviorIdentifiers
from mlagents_envs.base_env import BehaviorSpec
from mlagents.trainers.settings import TrainerSettings
from .mappo_optimizer_torch import TorchMAPPOOptimizer, MAPPOSettings

class MAPPOTrainer(RLTrainer):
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
        self.hyperparameters: MAPPOSettings = cast(
            MAPPOSettings, self.trainer_settings.hyperparameters
        )
        self.policy: TorchPolicy = None
        self.optimizer: TorchMAPPOOptimizer = None
        self.global_step = 0
        self.team_size = 2

    def _process_trajectory(self, trajectory: Trajectory) -> None:
        super()._process_trajectory(trajectory)
        agent_buffer_trajectory = trajectory.to_agentbuffer()

        if trajectory.agent_id < self.team_size:
            all_obs = self._collect_observations(agent_buffer_trajectory)
            all_actions = self._collect_actions(agent_buffer_trajectory)

            value_estimates = self.optimizer.compute_value_estimates(all_obs, all_actions)
            
            advantages, returns = self.optimizer.compute_advantages_and_returns(
                agent_buffer_trajectory, value_estimates, trajectory.next_obs, trajectory.done_reached
            )
            
            agent_buffer_trajectory[BufferKey.ADVANTAGES].set(advantages)
            agent_buffer_trajectory[BufferKey.DISCOUNTED_RETURNS].set(returns)

            self._append_to_update_buffer(agent_buffer_trajectory)

        if trajectory.done_reached:
            self._update_end_episode_stats(trajectory.agent_id, self.optimizer)

    def _collect_observations(self, buffer):
        return buffer[BufferKey.OBSERVATION]

    def _collect_actions(self, buffer):
        return buffer[BufferKey.ACTION]

    def create_optimizer(self) -> TorchMAPPOOptimizer:
        return TorchMAPPOOptimizer(self.policy, self.trainer_settings, self.team_size)

    def create_policy(
        self, parsed_behavior_id: BehaviorIdentifiers, behavior_spec: BehaviorSpec
    ) -> TorchPolicy:
        policy = TorchPolicy(
            self.seed,
            behavior_spec,
            self.trainer_settings.network_settings,
            conditional_sigma=False,
            tanh_squash=False,
        )
        self.policy = policy
        return policy

    def advance(self) -> None:
        if self.should_still_train:
            self.global_step += 1
            if self.global_step % self.hyperparameters.update_interval == 0:
                self.optimizer.update(self.update_buffer)
                self.update_buffer.clear()

    @staticmethod
    def get_trainer_name():
        return "mappo"

    @staticmethod
    def get_settings_type():
        return MAPPOSettings