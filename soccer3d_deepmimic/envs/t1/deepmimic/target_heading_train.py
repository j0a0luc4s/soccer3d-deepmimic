import os

import gymnasium

from soccer3d_deepmimic.envs.t1.deepmimic.refs import load_ref
from soccer3d_deepmimic.envs.t1.deepmimic import (
    env as t1_deepmimic_env,
)
from soccer3d_deepmimic.callbacks.subreward import (
    callback as subreward_callback,
)
from soccer3d_deepmimic.callbacks.general_schedule import (
    callback as general_schedule_callback,
)

from stable_baselines3 import PPO
from stable_baselines3.common import (
    env_util, vec_env, utils, callbacks, policies,
)


if __name__ == "__main__":
    ref = load_ref("t1_mjp_joystick")
    weights = {
        "imitation_reward_pose":             0.50,
        "imitation_reward_velocity":         0.05,
        "imitation_reward_end_effector":     0.15,
        "imitation_reward_root":             0.20,
        "imitation_reward_center_of_mass":   0.10,
        "target_heading_reward_orientation": 0.50,
        "target_heading_reward_velocity":    0.50,
        "cost_action":                       0.20,
    }
    scales = {
        "imitation_reward_pose":             1.0e+1,
        "imitation_reward_velocity_lin_vel": 5.0e-2,
        "imitation_reward_velocity_ang_vel": 5.0e-1,
        "imitation_reward_end_effector":     1.0e+2,
        "imitation_reward_root_lin_pos":     1.0e-1,
        "imitation_reward_root_ang_pos":     1.0e+0,
        "imitation_reward_root_lin_vel":     1.0e+0,
        "imitation_reward_root_ang_vel":     1.0e-1,
        "imitation_reward_center_of_mass":   1.0e-1,
        "target_heading_reward_orientation": 5.0e-1,
        "target_heading_reward_velocity":    1.0e+0,
    }

    def imitation_weight_schedule_fn(progress: float) -> float:
        if progress > 0.75:
            return -1.0 + 2.0*progress
        return 0.5

    def target_heading_weight_schedule_fn(progress: float) -> float:
        if progress > 0.75:
            return 2.0 - 2.0*progress
        return 0.5

    def make_env() -> gymnasium.Env:
        env = t1_deepmimic_env.T1DeepMimicEnv(
            ref=ref,
            task=t1_deepmimic_env.T1DeepMimicTask.TargetHeading,
            weights=weights,
            scales=scales,
            initial_state_noise_scale=0.01,
        )

        env.set_episode_length(100.0)
        env.set_imitation_weight(imitation_weight_schedule_fn(1.0))
        env.set_target_heading_weight(target_heading_weight_schedule_fn(1.0))

        return env

    env = env_util.make_vec_env(
        env_id=make_env,
        n_envs=16,
        vec_env_cls=vec_env.SubprocVecEnv,
    )

    tb_log_name = "t1_deepmimic_target_heading"
    tensorboard_log = "tensorboard_logs"

    latest_run_id = utils.get_latest_run_id(
        tensorboard_log, tb_log_name
    )

    tensorboard_log_save_path = os.path.join(
        tensorboard_log,
        f"{tb_log_name}_{latest_run_id + 1}"
    )

    model = PPO(
        policy=policies.ActorCriticPolicy,
        env=env,
        learning_rate=5e-4,
        n_steps=2048,
        batch_size=2048,
        n_epochs=3,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        clip_range_vf=None,
        normalize_advantage=True,
        ent_coef=0.0,
        vf_coef=0.5,
        max_grad_norm=0.5,
        use_sde=False,
        sde_sample_freq=-1,
        rollout_buffer_class=None,
        rollout_buffer_kwargs=None,
        target_kl=None,
        stats_window_size=100,
        tensorboard_log=tensorboard_log,
        policy_kwargs=None,
        verbose=1,
        seed=None,
        device="cpu",
        _init_setup_model=True,
    )

    model.learn(
        total_timesteps=200_000_000,
        callback=callbacks.CallbackList([
            callbacks.CheckpointCallback(
                save_freq=int(1_000_000/env.num_envs),
                save_path=os.path.join(
                    tensorboard_log_save_path, "checkpoints"
                ),
                name_prefix="model",
            ),
            subreward_callback.SubrewardCallback([
                "imitation_reward_pose",
                "imitation_reward_velocity",
                "imitation_reward_end_effector",
                "imitation_reward_root",
                "imitation_reward_center_of_mass",
                "target_heading_reward_orientation",
                "target_heading_reward_velocity",
                "cost_action",
            ]),
            general_schedule_callback.GeneralScheduleCallback(
                "imitation_weight",
                imitation_weight_schedule_fn,
            ),
            general_schedule_callback.GeneralScheduleCallback(
                "target_heading_weight",
                target_heading_weight_schedule_fn,
            ),
        ]),
        tb_log_name=tb_log_name,
        progress_bar=True,
    )

    env.close()
