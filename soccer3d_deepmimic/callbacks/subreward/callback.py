from stable_baselines3.common.callbacks import BaseCallback


class SubrewardCallback(BaseCallback):
    def __init__(
        self,
        reward_keys: list[str],
        verbose: int = 0,
    ):
        super().__init__(verbose=verbose)

        self.reward_keys = reward_keys
        self.rewards = {}

    def _on_training_start(self) -> None:
        num_envs = self.training_env.num_envs
        for reward_key in self.reward_keys:
            self.rewards[reward_key] = [0.0] * num_envs

    def _on_step(self) -> bool:
        infos = self.locals["infos"]
        dones = self.locals["dones"]

        for env_idx, info in enumerate(infos):
            for reward_key in self.reward_keys:
                self.rewards[reward_key][env_idx] += info[reward_key]

        for env_idx, done in enumerate(dones):
            if not done:
                continue

            for reward_key in self.reward_keys:
                self.logger.record_mean(
                    f"rollout/{reward_key}",
                    self.rewards[reward_key][env_idx]
                )

                self.rewards[reward_key][env_idx] = 0.0

        return True
