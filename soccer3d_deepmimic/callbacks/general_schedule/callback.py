from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.type_aliases import Schedule


class GeneralScheduleCallback(BaseCallback):
    def __init__(
        self,
        parameter_name: str,
        schedule_fn: Schedule,
        verbose: int = 0,
    ):
        super().__init__(verbose=verbose)
        self.parameter_name = parameter_name
        self.schedule_fn = schedule_fn

    def _on_training_start(self) -> None:
        self.total_timesteps = self.locals["total_timesteps"]

    def _on_rollout_end(self) -> None:
        progress = 1.0 - self.num_timesteps / self.total_timesteps

        parameter_value = self.schedule_fn(progress)

        self.training_env.env_method(
            f"set_{self.parameter_name}", parameter_value
        )

        self.logger.record(
            f"train/{self.parameter_name}", parameter_value
        )

    def _on_step(self) -> bool:
        return True
