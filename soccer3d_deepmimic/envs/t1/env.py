from typing import Dict
from numpy.typing import NDArray

import os

import numpy as np

from gymnasium.envs.mujoco import MujocoEnv

from robot_descriptions import booster_t1_mj_description

import mujoco


DEFAULT_CAMERA_CONFIG = {
    "trackbodyid": 1,
    "distance": 2.0,
    "lookat": np.array((0.0, 0.0, 2.0)),
    "elevation": -20.0,
    "type": mujoco.mjtCamera.mjCAMERA_TRACKING
}


class T1Env(MujocoEnv):
    def __init__(
        self,
        **kwargs,
    ):
        MujocoEnv.__init__(
            self,
            model_path=os.path.join(
                booster_t1_mj_description.PACKAGE_PATH, "scene.xml",
            ),
            frame_skip=4,
            observation_space=None,
            default_camera_config=DEFAULT_CAMERA_CONFIG,
            **kwargs,
        )

        self.model.opt.timestep = 0.005

        self.metadata = {
            "render_modes": [
                "human",
                "rgb_array",
                "depth_array",
                "rgbd_tuple",
            ],
            "render_fps": int(np.round(1.0 / self.dt)),
        }

    def set_episode_length(
        self,
        episode_length: float,
    ):
        assert episode_length > 0.0, \
            "Episode length must be greater than zero."

        self.next_episode_length = round(episode_length)

    def _get_truncated(
        self,
    ) -> bool:
        truncated = self.step_count >= self.episode_length

        return truncated

    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[
        NDArray[np.float64], np.float64, bool, bool, Dict[str, np.float64]
    ]:
        self.do_simulation(action, self.frame_skip)

        self.step_count += 1

        observation, reward, terminated, truncated, info = self.t1_step(action)

        self.last_action = action

        return observation, reward, terminated, truncated, info

    def reset_model(self) -> NDArray[np.float64]:
        self.episode_length = self.next_episode_length

        self.step_count = 0

        observation = self.reset_t1_model()

        self.last_action = np.zeros(self.model.nu, dtype=np.float32)

        return observation

    # methods to override:
    # ----------------------------
    def t1_step(
        self, action: NDArray[np.float32]
    ) -> tuple[
        NDArray[np.float64], np.float64, bool, bool, Dict[str, np.float64]
    ]:
        raise NotImplementedError

    def reset_t1_model(self) -> NDArray[np.float64]:
        """
        Reset the T1 robot degrees of freedom (qpos and qvel).
        Implement this in each environment subclass.
        """
        raise NotImplementedError
