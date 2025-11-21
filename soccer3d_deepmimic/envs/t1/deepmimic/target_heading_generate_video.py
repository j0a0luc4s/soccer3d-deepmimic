import os

from soccer3d_deepmimic.envs.t1.deepmimic.refs import load_ref
from soccer3d_deepmimic.envs.t1.deepmimic import (
    env as t1_deepmimic_env,
)

from stable_baselines3 import PPO
from stable_baselines3.common import (
    monitor, utils,
)

import cv2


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

    env = t1_deepmimic_env.T1DeepMimicEnv(
        ref=ref,
        task=t1_deepmimic_env.T1DeepMimicTask.TargetHeading,
        weights=weights,
        scales=scales,
        initial_state_noise_scale=0.01,
        render_mode="rgb_array",
        width=1280, height=720,
    )

    env.set_episode_length(1000.0)
    env.set_imitation_weight(0.5)
    env.set_target_heading_weight(0.5)
    env.set_task_cycle_length(500.0)

    monitor_env = monitor.Monitor(env)

    tb_log_name = "t1_deepmimic_target_heading"
    tensorboard_log = "tensorboard_logs"

    latest_run_id = utils.get_latest_run_id(
        tensorboard_log, tb_log_name
    )

    model_save_path = os.path.join(
        tensorboard_log,
        f"{tb_log_name}_{latest_run_id}",
        "checkpoints",
    )

    video_save_path = os.path.join(
        tensorboard_log,
        f"{tb_log_name}_{latest_run_id}",
        "video.mp4",
    )

    model = PPO.load(
        path=os.path.join(model_save_path, "model_200000000_steps.zip"),
        env=monitor_env,
        device="cpu",
        custom_objects=None,
        print_system_info=False,
        force_reset=True,
    )

    frames = []

    for episode in range(3):
        obs, _ = monitor_env.reset()
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = monitor_env.step(action)
            done = terminated or truncated

            frames.append(
                cv2.cvtColor(monitor_env.render(), cv2.COLOR_RGB2BGR),
            )

    video_writer = cv2.VideoWriter(
        video_save_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        monitor_env.metadata["render_fps"],
        (frames[0].shape[1], frames[0].shape[0]),
    )

    for frame in frames:
        video_writer.write(frame)

    video_writer.release()

    monitor_env.close()
