from typing import Callable

from gymnasium import spaces

import torch

from stable_baselines3.common import policies


class SeparateLRPolicy(policies.ActorCriticPolicy):
    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Callable[[float], float],
        actor_learning_rate: float = 3e-4,
        critic_learning_rate: float = 3e-4,
        *args,
        **kwargs,
    ):
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            *args,
            **kwargs,
        )

        self.actor_learning_rate = actor_learning_rate
        self.critic_learning_rate = critic_learning_rate

    def _setup_optimizer(self) -> torch.optim.Optimizer:
        actor_params = (
            list(self.action_net.parameters()) +
            list(self.mlp_extractor.policy_net.parameters())
        )
        critic_params = (
            list(self.value_net.parameters()) +
            list(self.mlp_extractor.value_net.parameters())
        )

        optimizer = torch.optim.Adam([
            {'params': actor_params,  'lr': self.actor_learning_rate},
            {'params': critic_params, 'lr': self.critic_learning_rate},
        ])

        return optimizer
