from typing import Dict, Tuple
from numpy.typing import NDArray

from enum import Enum

import numpy as np
from quaternion import quaternion

from scipy.spatial.transform import Rotation

from gymnasium import spaces, utils
from soccer3d_deepmimic.envs.t1 import env as t1_env

import mujoco


class T1DeepMimicTask(Enum):
    Imitate = 1
    TargetHeading = 2


class T1DeepMimicEnv(utils.EzPickle, t1_env.T1Env):
    def __init__(
        self,
        ref: Dict[str, NDArray[np.float64]],
        task: T1DeepMimicTask,
        weights: Dict[str, float],
        scales: Dict[str, float],
        initial_state_noise_scale: float = 0.01,
        **kwargs,
    ):
        utils.EzPickle.__init__(
            self,
            ref,
            task,
            weights,
            scales,
            initial_state_noise_scale,
            **kwargs,
        )

        t1_env.T1Env.__init__(
            self,
            **kwargs,
        )

        self._trunk_ids = np.array([
            mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, "Trunk",
            ),
        ])

        self._end_effector_ids = np.array([
            mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, "left_foot_link"
            ),
            mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, "right_foot_link"
            ),
            mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, "left_hand_link"
            ),
            mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, "right_hand_link"
            ),
        ])

        assert "qposs" in ref.keys(), \
            "Missing \"qposs\" key in ref dict."
        assert "qvels" in ref.keys(), \
            "Missing \"qvels\" key in ref dict."
        assert "xiposs" in ref.keys(), \
            "Missing \"xiposs\" key in ref dict."
        assert "xmats" in ref.keys(), \
            "Missing \"xmats\" key in ref dict."
        assert "cvels" in ref.keys(), \
            "Missing \"cvels\" key in ref dict."
        assert "subtree_coms" in ref.keys(), \
            "Missing \"subtree_coms\" key in ref dict."

        assert (
            ref["qposs"].shape[0] == ref["qvels"].shape[0] and
            ref["qposs"].shape[0] == ref["xiposs"].shape[0] and
            ref["qposs"].shape[0] == ref["xmats"].shape[0] and
            ref["qposs"].shape[0] == ref["cvels"].shape[0] and
            ref["qposs"].shape[0] == ref["subtree_coms"].shape[0]
        ), "Ref dict must have matching length values."

        self._ref_qposs = ref["qposs"]
        self._ref_qvels = ref["qvels"]
        self._ref_xiposs = ref["xiposs"]
        self._ref_xmats = ref["xmats"]
        self._ref_cvels = ref["cvels"]
        self._ref_subtree_coms = ref["subtree_coms"]

        self._ref_xiposs_rel_trunk = (
            (
                self._ref_xiposs -
                self._ref_xiposs[:, self._trunk_ids]
            )
            @ self._ref_xmats[:, self._trunk_ids].reshape(
                self._ref_xmats.shape[0], 3, 3
            )
        )
        self._ref_xmats_rel_trunk = (
            np.transpose(self._ref_xmats[:, self._trunk_ids].reshape(
                self._ref_xmats.shape[0], -1, 3, 3
            ), axes=(0, 1, 3, 2))
            @ self._ref_xmats.reshape(self._ref_xmats.shape[0], -1, 3, 3)
        )

        self._ref_lin_vels = self._ref_cvels[:, :, :3]
        self._ref_ang_vels = self._ref_cvels[:, :, 3:6]

        self._ref_lin_vels_rel_trunk = (
            (
                self._ref_lin_vels -
                self._ref_lin_vels[:, self._trunk_ids] -
                np.cross(
                    self._ref_ang_vels[:, self._trunk_ids],
                    (
                        self._ref_xiposs -
                        self._ref_xiposs[:, self._trunk_ids]
                    ),
                )
            )
            @ self._ref_xmats[:, self._trunk_ids].reshape(
                self._ref_xmats.shape[0], 3, 3
            )
        )
        self._ref_ang_vels_rel_trunk = (
            (
                self._ref_ang_vels -
                self._ref_ang_vels[:, self._trunk_ids]
            )
            @ self._ref_xmats[:, self._trunk_ids].reshape(
                self._ref_xmats.shape[0], 3, 3
            )
        )

        self._weights = weights
        self._scales = scales
        self._task = task
        self._initial_state_noise_scale = initial_state_noise_scale

        trunk_z_pitch_roll_shape = (3,)
        jnt_qpos_shape = (self.model.jnt_range[1:].shape[0],)
        qvel_shape = (self.model.nv,)
        xipos_rel_trunk_shape = np.delete(
            self.data.xipos,
            [0, *self._trunk_ids], axis=0,
        ).shape
        xmat_rel_trunk_shape = np.delete(
            self.data.xmat.reshape(-1, 3, 3),
            [0, *self._trunk_ids], axis=0,
        )[..., :-1].shape
        lin_vel_rel_trunk_shape = np.delete(
            self.data.cvel[:, :3],
            [0, *self._trunk_ids], axis=0,
        ).shape
        ang_vel_rel_trunk_shape = np.delete(
            self.data.cvel[:, 3:6],
            [0, *self._trunk_ids], axis=0,
        ).shape

        observation_space_dict = {
            "imitation": spaces.Dict({
                "trunk_z_pitch_roll": spaces.Box(
                    low=(
                        np.array([0.0,   -np.pi/2, -np.pi])
                    ),
                    high=(
                        np.array([np.inf, np.pi/2,  np.pi])
                    ),
                    dtype=np.float64,
                ),
                "jnt_qpos": spaces.Box(
                    low=(
                        self.model.jnt_range[1:, 0]
                    ),
                    high=(
                        self.model.jnt_range[1:, 1]
                    ),
                    dtype=np.float64,
                ),
                "qvel": spaces.Box(
                    low=-np.inf, high=np.inf,
                    shape=qvel_shape, dtype=np.float64,
                ),
                "xipos_rel_trunk": spaces.Box(
                    low=-np.inf, high=np.inf,
                    shape=xipos_rel_trunk_shape, dtype=np.float64,
                ),
                "xmat_rel_trunk": spaces.Box(
                    low=-1.0, high=1.0,
                    shape=xmat_rel_trunk_shape, dtype=np.float64,
                ),
                "lin_vel_rel_trunk": spaces.Box(
                    low=-np.inf, high=np.inf,
                    shape=lin_vel_rel_trunk_shape, dtype=np.float64,
                ),
                "ang_vel_rel_trunk": spaces.Box(
                    low=-np.inf, high=np.inf,
                    shape=ang_vel_rel_trunk_shape, dtype=np.float64,
                ),
            }),
        }

        observation_structure = {
            "imitation": {
                "trunk_z_pitch_roll": trunk_z_pitch_roll_shape,
                "jnt_qpos":           jnt_qpos_shape,
                "qvel":               qvel_shape,
                "xipos_rel_trunk":    xipos_rel_trunk_shape,
                "xmat_rel_trunk":     xmat_rel_trunk_shape,
                "lin_vel_rel_trunk":  lin_vel_rel_trunk_shape,
                "ang_vel_rel_trunk":  ang_vel_rel_trunk_shape,
            },
        }

        match self._task:
            case T1DeepMimicTask.Imitate:
                pass
            case T1DeepMimicTask.TargetHeading:
                target_trunk_yaw_rel_trunk_shape = (1,)
                target_trunk_vx_vy_rel_trunk_shape = (2,)

                observation_space_dict["task"] = spaces.Dict({
                    "target_trunk_yaw_rel_trunk": spaces.Box(
                        low=-np.pi, high=np.pi,
                        shape=target_trunk_yaw_rel_trunk_shape,
                        dtype=np.float64,
                    ),
                    "target_trunk_vx_vy_rel_trunk": spaces.Box(
                        low=-np.inf, high=np.inf,
                        shape=target_trunk_vx_vy_rel_trunk_shape,
                        dtype=np.float64,
                    ),
                })

                observation_structure["task"] = {
                    "target_trunk_yaw_rel_trunk": (
                        target_trunk_yaw_rel_trunk_shape
                    ),
                    "target_trunk_vx_vy_rel_trunk": (
                        target_trunk_vx_vy_rel_trunk_shape
                    ),
                }

        self.original_observation_space = spaces.Dict(
            observation_space_dict,
        )
        self.observation_space = spaces.utils.flatten_space(
            self.original_observation_space,
        )
        self.observation_structure = observation_structure

    def set_episode_length(
        self,
        episode_length: float,
    ):
        assert episode_length < self._ref_qposs.shape[0], \
            f"Ref dict values must have at least more than \
            episode_length={episode_length} length."

        t1_env.T1Env.set_episode_length(self, episode_length)

    def _get_observation(
        self,
    ) -> Tuple[NDArray[np.float64], Dict[str, NDArray[np.float64]]]:
        trunk_z = self.data.qpos[2]
        trunk_yaw, trunk_pitch, trunk_roll = Rotation.from_quat(
            np.roll(self.data.qpos[3:7], -1)
        ).as_euler("zyx")
        trunk_z_pitch_roll = np.array([trunk_z, trunk_pitch, trunk_roll])

        jnt_qpos = self.data.qpos[7:]

        qvel = self.data.qvel

        xipos_rel_trunk = (
            (
                self.data.xipos -
                self.data.xipos[self._trunk_ids]
            )
            @ self.data.xmat[self._trunk_ids].reshape(
                3, 3
            )
        )
        xmat_rel_trunk = (
            np.transpose(self.data.xmat[self._trunk_ids].reshape(
                -1, 3, 3
            ), axes=(0, 2, 1))
            @ self.data.xmat.reshape(-1, 3, 3)
        )

        lin_vel = self.data.cvel[:, :3]
        ang_vel = self.data.cvel[:, 3:6]

        lin_vel_rel_trunk = (
            (
                lin_vel -
                lin_vel[self._trunk_ids] -
                np.cross(
                    ang_vel[self._trunk_ids],
                    (
                        self.data.xipos -
                        self.data.xipos[self._trunk_ids]
                    ),
                )
            )
            @ self.data.xmat[self._trunk_ids].reshape(
                3, 3
            )
        )
        ang_vel_rel_trunk = (
            (
                ang_vel -
                ang_vel[self._trunk_ids]
            )
            @ self.data.xmat[self._trunk_ids].reshape(
                3, 3
            )
        )

        observation_dict = {
            "imitation": {
                "trunk_z_pitch_roll": trunk_z_pitch_roll,
                "jnt_qpos":           jnt_qpos,
                "qvel":               qvel,
                "xipos_rel_trunk":    np.delete(
                    xipos_rel_trunk,
                    [0, *self._trunk_ids], axis=0
                ),
                "xmat_rel_trunk":     np.delete(
                    xmat_rel_trunk,
                    [0, *self._trunk_ids], axis=0
                )[..., :-1],
                "lin_vel_rel_trunk": np.delete(
                    lin_vel_rel_trunk,
                    [0, *self._trunk_ids], axis=0
                ),
                "ang_vel_rel_trunk": np.delete(
                    ang_vel_rel_trunk,
                    [0, *self._trunk_ids], axis=0
                ),
            }
        }

        full_observation_dict = {
            "imitation": {
                "trunk_z_pitch_roll": trunk_z_pitch_roll,
                "jnt_qpos":           jnt_qpos,
                "qvel":               qvel,
                "xipos_rel_trunk":    xipos_rel_trunk,
                "xmat_rel_trunk":     xmat_rel_trunk,
                "lin_vel_rel_trunk":  lin_vel_rel_trunk,
                "ang_vel_rel_trunk":  ang_vel_rel_trunk,
            },
        }

        match self._task:
            case T1DeepMimicTask.Imitate:
                pass
            case T1DeepMimicTask.TargetHeading:
                trunk_vx_vy = qvel[:2]

                target_trunk_yaw_rel_trunk = (
                    self.task_goal["target_trunk_yaw"] -
                    trunk_yaw
                )
                target_trunk_yaw_rel_trunk = np.arctan2(
                    np.sin(target_trunk_yaw_rel_trunk),
                    np.cos(target_trunk_yaw_rel_trunk),
                )

                target_trunk_vx_vy_rel_trunk = (
                    self.task_goal["target_trunk_vx_vy"] -
                    trunk_vx_vy
                )

                observation_dict["task"] = {
                    "target_trunk_yaw_rel_trunk": (
                        target_trunk_yaw_rel_trunk
                    ),
                    "target_trunk_vx_vy_rel_trunk": (
                        target_trunk_vx_vy_rel_trunk
                    ),
                }

                full_observation_dict["task"] = {
                    "target_trunk_yaw_rel_trunk": (
                        target_trunk_yaw_rel_trunk
                    ),
                    "target_trunk_vx_vy_rel_trunk": (
                        target_trunk_vx_vy_rel_trunk
                    ),
                }

        observation = spaces.utils.flatten(
            self.original_observation_space, observation_dict
        )

        return observation, full_observation_dict

    def _get_reward(
        self,
        full_observation_dict: Dict[str, NDArray[np.float64]],
        action: NDArray[np.float32],
    ) -> Tuple[np.float64, Dict[str, np.float64]]:
        cost_action = self._get_cost_action(full_observation_dict, action)

        match self._task:
            case T1DeepMimicTask.Imitate:
                imitation_reward, imitation_reward_info = (
                    self._get_imitation_reward(
                        full_observation_dict, action
                    )
                )
                return (
                    imitation_reward -
                    self._weights["cost_action"] * cost_action
                ), {
                    **imitation_reward_info,
                    "cost_action": cost_action,
                }
            case T1DeepMimicTask.TargetHeading:
                imitation_reward, imitation_reward_info = (
                    self._get_imitation_reward(
                        full_observation_dict, action
                    )
                )
                target_heading_reward, target_heading_reward_info = (
                    self._get_target_heading_reward(
                        full_observation_dict, action
                    )
                )
                return (
                    self.imitation_weight * imitation_reward +
                    self.target_heading_weight * target_heading_reward -
                    self._weights["cost_action"] * cost_action
                ), {
                    **imitation_reward_info,
                    **target_heading_reward_info,
                    "imitation_weight": self.imitation_weight,
                    "target_heading_weight": self.target_heading_weight,
                    "cost_action": cost_action,
                }

    def _get_cost_action(
        self,
        full_observation_dict: Dict[str, NDArray[np.float64]],
        action: NDArray[np.float32],
    ) -> np.float64:
        return ((action - self.last_action) ** 2).mean()

    def _get_imitation_reward(
        self,
        full_observation_dict: Dict[str, NDArray[np.float64]],
        action: NDArray[np.float32],
    ) -> Tuple[np.float64, Dict[str, np.float64]]:
        ref_idx = self.init_ref_idx + self.step_count

        (
            reward_pose,
            reward_pose_norm_mean_squared_error,
        ) = self._get_imitation_reward_pose(
            ref_idx, full_observation_dict, action,
        )
        (
            reward_velocity,
            reward_velocity_lin_vel_norm_mean_squared_error,
            reward_velocity_ang_vel_norm_mean_squared_error,
        ) = self._get_imitation_reward_velocity(
            ref_idx, full_observation_dict, action,
        )
        (
            reward_end_effector,
            reward_end_effector_norm_mean_squared_error,
        ) = self._get_imitation_reward_end_effector(
            ref_idx, full_observation_dict, action,
        )
        (
            reward_root,
            reward_root_lin_pos_norm_mean_squared_error,
            reward_root_ang_pos_norm_mean_squared_error,
            reward_root_lin_vel_norm_mean_squared_error,
            reward_root_ang_vel_norm_mean_squared_error,
        ) = self._get_imitation_reward_root(
            ref_idx, full_observation_dict, action,
        )
        (
            reward_center_of_mass,
            reward_center_of_mass_norm_mean_squared_error,
        ) = self._get_imitation_reward_center_of_mass(
            ref_idx, full_observation_dict, action,
        )

        reward = np.float64(
            self._weights["imitation_reward_pose"] * (
                reward_pose
            ) +
            self._weights["imitation_reward_velocity"] * (
                reward_velocity
            ) +
            self._weights["imitation_reward_end_effector"] * (
                reward_end_effector
            ) +
            self._weights["imitation_reward_root"] * (
                reward_root
            ) +
            self._weights["imitation_reward_center_of_mass"] * (
                reward_center_of_mass
            )
        )
        reward_info = {
            "imitation_reward_pose":           reward_pose,
            "imitation_reward_velocity":       reward_velocity,
            "imitation_reward_end_effector":   reward_end_effector,
            "imitation_reward_root":           reward_root,
            "imitation_reward_center_of_mass": reward_center_of_mass,
            "imitation_reward_pose_mean_squared_error": (
                reward_pose_norm_mean_squared_error
            ),
            "imitation_reward_velocity_lin_vel_norm_mean_squared_error": (
                reward_velocity_lin_vel_norm_mean_squared_error
            ),
            "imitation_reward_velocity_ang_vel_norm_mean_squared_error": (
                reward_velocity_ang_vel_norm_mean_squared_error
            ),
            "imitation_reward_end_effector_norm_mean_squared_error": (
                reward_end_effector_norm_mean_squared_error
            ),
            "imitation_reward_root_lin_pos_norm_mean_squared_error": (
                reward_root_lin_pos_norm_mean_squared_error
            ),
            "imitation_reward_root_ang_pos_norm_mean_squared_error": (
                reward_root_ang_pos_norm_mean_squared_error
            ),
            "imitation_reward_root_lin_vel_norm_mean_squared_error": (
                reward_root_lin_vel_norm_mean_squared_error
            ),
            "imitation_reward_root_ang_vel_norm_mean_squared_error": (
                reward_root_ang_vel_norm_mean_squared_error
            ),
            "imitation_reward_center_of_mass_norm_mean_squared_error": (
                reward_center_of_mass_norm_mean_squared_error
            ),
        }

        return reward, reward_info

    def _get_imitation_reward_pose(
        self,
        ref_idx: int,
        full_observation_dict: Dict[str, NDArray[np.float64]],
        action: NDArray[np.float32],
    ) -> Tuple[np.float64, np.float64]:
        xmat_rel_trunk = (
            full_observation_dict["imitation"]["xmat_rel_trunk"]
        )
        ref_xmat_rel_trunk = self._ref_xmats_rel_trunk[ref_idx]

        ref_xmat_rel_xmat = np.transpose(
            xmat_rel_trunk, axes=(0, 2, 1)
        ) @ ref_xmat_rel_trunk

        squared_errors = np.arccos(np.clip(
            (np.trace(ref_xmat_rel_xmat, axis1=1, axis2=2) - 1)/2,
            -1.0, 1.0,
        )) ** 2
        mean_squared_error = squared_errors.mean()

        norm_mean_squared_error = (
            self._scales["imitation_reward_pose"] *
            mean_squared_error
        )

        return np.exp(-norm_mean_squared_error), norm_mean_squared_error

    def _get_imitation_reward_velocity(
        self,
        ref_idx: int,
        full_observation_dict: Dict[str, NDArray[np.float64]],
        action: NDArray[np.float32],
    ) -> Tuple[np.float64, np.float64, np.float64]:
        lin_vel_rel_trunk = (
            full_observation_dict["imitation"]["lin_vel_rel_trunk"]
        )
        ang_vel_rel_trunk = (
            full_observation_dict["imitation"]["ang_vel_rel_trunk"]
        )
        ref_lin_vel_rel_trunk = self._ref_lin_vels_rel_trunk[ref_idx]
        ref_ang_vel_rel_trunk = self._ref_ang_vels_rel_trunk[ref_idx]

        ref_lin_vel_rel_lin_vel = (
            ref_lin_vel_rel_trunk - lin_vel_rel_trunk
        )
        ref_ang_vel_rel_ang_vel = (
            ref_ang_vel_rel_trunk - ang_vel_rel_trunk
        )

        lin_vel_squared_errors = np.sum((ref_lin_vel_rel_lin_vel) ** 2, axis=1)
        ang_vel_squared_errors = np.sum((ref_ang_vel_rel_ang_vel) ** 2, axis=1)
        lin_vel_mean_squared_error = lin_vel_squared_errors.mean()
        ang_vel_mean_squared_error = ang_vel_squared_errors.mean()

        lin_vel_norm_mean_squared_error = (
            self._scales["imitation_reward_velocity_lin_vel"] *
            lin_vel_mean_squared_error
        )
        ang_vel_norm_mean_squared_error = (
            self._scales["imitation_reward_velocity_ang_vel"] *
            ang_vel_mean_squared_error
        )

        norm_mean_squared_error = (
            lin_vel_norm_mean_squared_error +
            ang_vel_norm_mean_squared_error
        ) * 0.5

        return (
            np.exp(-norm_mean_squared_error),
            lin_vel_norm_mean_squared_error,
            ang_vel_norm_mean_squared_error,
        )

    def _get_imitation_reward_end_effector(
        self,
        ref_idx: int,
        full_observation_dict: Dict[str, NDArray[np.float64]],
        action: NDArray[np.float32],
    ) -> Tuple[np.float64, np.float64]:
        xipos_rel_trunk = (
            full_observation_dict["imitation"]["xipos_rel_trunk"]
        )

        end_effector_xipos_rel_trunk = (
            xipos_rel_trunk[self._end_effector_ids]
        )
        end_effector_ref_xipos_rel_trunk = (
            self._ref_xiposs_rel_trunk[ref_idx][self._end_effector_ids]
        )

        end_effector_ref_xipos_rel_xipos = (
            end_effector_ref_xipos_rel_trunk - end_effector_xipos_rel_trunk
        )

        squared_errors = np.sum(
            (end_effector_ref_xipos_rel_xipos) ** 2, axis=1
        )
        mean_squared_error = squared_errors.mean()

        norm_mean_squared_error = (
            self._scales["imitation_reward_end_effector"] *
            mean_squared_error
        )

        return np.exp(-norm_mean_squared_error), norm_mean_squared_error

    def _get_imitation_reward_root(
        self,
        ref_idx: int,
        full_observation_dict: Dict[str, NDArray[np.float64]],
        action: NDArray[np.float32],
    ) -> Tuple[np.float64, np.float64, np.float64, np.float64, np.float64]:
        lin_pos = self.data.qpos[:3]
        ang_pos = quaternion(*self.data.qpos[3:7])
        lin_vel = self.data.qvel[:3]
        ang_vel = self.data.qvel[3:6]
        ref_lin_pos = self._ref_qposs[ref_idx][:3]
        ref_ang_pos = quaternion(*self._ref_qposs[ref_idx][3:7])
        ref_lin_vel = self._ref_qvels[ref_idx][:3]
        ref_ang_vel = self._ref_qvels[ref_idx][3:6]

        ref_lin_pos_rel_lin_pos = (
            ref_lin_pos - lin_pos
        )
        ref_ang_pos_rel_ang_pos = (
            ref_ang_pos * ang_pos.conj()
        )
        ref_lin_vel_rel_lin_vel = (
            ref_lin_vel - lin_vel
        )
        ref_ang_vel_rel_ang_vel = (
            ref_ang_vel - ang_vel
        )

        lin_pos_mean_squared_error = np.sum(ref_lin_pos_rel_lin_pos ** 2)
        ang_pos_mean_squared_error = ref_ang_pos_rel_ang_pos.angle() ** 2
        lin_vel_mean_squared_error = np.sum(ref_lin_vel_rel_lin_vel ** 2)
        ang_vel_mean_squared_error = np.sum(ref_ang_vel_rel_ang_vel ** 2)

        lin_pos_norm_mean_squared_error = (
            self._scales["imitation_reward_root_lin_pos"] *
            lin_pos_mean_squared_error
        )
        ang_pos_norm_mean_squared_error = (
            self._scales["imitation_reward_root_ang_pos"] *
            ang_pos_mean_squared_error
        )
        lin_vel_norm_mean_squared_error = (
            self._scales["imitation_reward_root_lin_vel"] *
            lin_vel_mean_squared_error
        )
        ang_vel_norm_mean_squared_error = (
            self._scales["imitation_reward_root_ang_vel"] *
            ang_vel_mean_squared_error
        )

        norm_mean_squared_error = (
            lin_pos_norm_mean_squared_error +
            ang_pos_norm_mean_squared_error +
            lin_vel_norm_mean_squared_error +
            ang_vel_norm_mean_squared_error
        ) * 0.25

        return (
            np.exp(-norm_mean_squared_error),
            lin_pos_norm_mean_squared_error,
            ang_pos_norm_mean_squared_error,
            lin_vel_norm_mean_squared_error,
            ang_vel_norm_mean_squared_error,
        )

    def _get_imitation_reward_center_of_mass(
        self,
        ref_idx: int,
        full_observation_dict: Dict[str, NDArray[np.float64]],
        action: NDArray[np.float32],
    ) -> Tuple[np.float64, np.float64]:
        trunk_com = self.data.subtree_com[self._trunk_ids]
        trunk_ref_com = self._ref_subtree_coms[ref_idx][self._trunk_ids]

        trunk_ref_com_rel_com = (
            trunk_ref_com - trunk_com
        )

        squared_errors = np.sum(
            trunk_ref_com_rel_com ** 2, axis=1
        )
        mean_squared_error = squared_errors.mean()

        norm_mean_squared_error = (
            self._scales["imitation_reward_center_of_mass"] *
            mean_squared_error
        )

        return np.exp(-norm_mean_squared_error), norm_mean_squared_error

    def set_imitation_weight(
        self,
        imitation_weight: float,
    ):
        self.imitation_weight = imitation_weight

    def set_target_heading_weight(
        self,
        target_heading_weight: float,
    ):
        self.target_heading_weight = target_heading_weight

    def _get_target_heading_reward(
        self,
        full_observation_dict: Dict[str, NDArray[np.float64]],
        action: NDArray[np.float32],
    ) -> Tuple[np.float64, Dict[str, np.float64]]:
        (
            reward_orientation,
            reward_orientation_norm_mean_squared_error,
        ) = self._get_target_heading_reward_orientation(
            full_observation_dict, action,
        )
        (
            reward_velocity,
            reward_velocity_norm_mean_squared_error,
        ) = self._get_target_heading_reward_velocity(
            full_observation_dict, action,
        )

        reward = np.float64(
            self._weights["target_heading_reward_orientation"] * (
                reward_orientation
            ) +
            self._weights["target_heading_reward_velocity"] * (
                reward_velocity
            )
        )
        reward_info = {
            "target_heading_reward_orientation": reward_orientation,
            "target_heading_reward_velocity": reward_velocity,
            "target_heading_reward_orientation_norm_mean_squared_error": (
                reward_orientation_norm_mean_squared_error,
            ),
            "target_heading_reward_velocity_norm_mean_squared_error": (
                reward_velocity_norm_mean_squared_error,
            ),
        }

        return reward, reward_info

    def _get_target_heading_reward_orientation(
        self,
        full_observation_dict: Dict[str, NDArray[np.float64]],
        action: NDArray[np.float32],
    ) -> Tuple[np.float64, np.float64]:
        target_trunk_yaw_rel_trunk = (
            full_observation_dict["task"]["target_trunk_yaw_rel_trunk"]
        )

        mean_squared_error = np.sum(target_trunk_yaw_rel_trunk ** 2)

        norm_mean_squared_error = (
            self._scales["target_heading_reward_orientation"] *
            mean_squared_error
        )

        return np.exp(-norm_mean_squared_error), norm_mean_squared_error

    def _get_target_heading_reward_velocity(
        self,
        full_observation_dict: Dict[str, NDArray[np.float64]],
        action: NDArray[np.float32],
    ) -> Tuple[np.float64, np.float64]:
        target_trunk_vx_vy_rel_trunk = (
            full_observation_dict["task"]["target_trunk_vx_vy_rel_trunk"]
        )

        mean_squared_error = np.sum(target_trunk_vx_vy_rel_trunk ** 2)

        norm_mean_squared_error = (
            self._scales["target_heading_reward_velocity"] *
            mean_squared_error
        )

        return np.exp(-norm_mean_squared_error), norm_mean_squared_error

    def _get_terminated(
        self,
        full_observation_dict: Dict[str, np.array],
        action: NDArray[np.float32],
    ) -> bool:
        trunk_z_pitch_roll = (
            full_observation_dict["imitation"]["trunk_z_pitch_roll"]
        )

        terminated = trunk_z_pitch_roll[0] < 0.5

        return terminated

    def set_task_cycle_length(
        self,
        task_cycle_length: float,
    ):
        assert task_cycle_length > 0.0, \
            "Task cycle length must be greater than zero."

        self.task_cycle_length = round(task_cycle_length)

    def sample_task_goal(self) -> Dict[str, NDArray[np.float64]]:
        match self._task:
            case T1DeepMimicTask.Imitate:
                return {}
            case T1DeepMimicTask.TargetHeading:
                return {
                    "target_trunk_yaw": self.np_random.uniform(
                        low=-np.pi, high=np.pi,
                        size=(1,),
                    ),
                    "target_trunk_vx_vy": self.np_random.uniform(
                        low=-1.0, high=1.0,
                        size=(2,),
                    ),
                }

    def t1_step(
            self, action: NDArray[np.float32],
    ) -> tuple[
        NDArray[np.float64], np.float64, bool, bool, Dict[str, np.float64],
    ]:

        observation, full_observation_dict = self._get_observation()
        reward, reward_info = self._get_reward(full_observation_dict, action)
        terminated = self._get_terminated(full_observation_dict, action)
        truncated = self._get_truncated()
        info = {
            **reward_info
        }

        if (
            hasattr(self, "task_cycle_length") and
            self.step_count % self.task_cycle_length == 0
        ):
            self.task_goal = self.sample_task_goal()

        return observation, reward, terminated, truncated, info

    def reset_t1_model(self):
        self.init_ref_idx = self.np_random.integers(
            0, self._ref_qposs.shape[0] - self.episode_length,
        )

        self.task_goal = self.sample_task_goal()

        qpos = self._ref_qposs[self.init_ref_idx].copy()
        qpos[7:] = qpos[7:] + self.np_random.uniform(
            low=-self._initial_state_noise_scale,
            high=self._initial_state_noise_scale,
            size=self.model.nq - 7,
        )
        qvel = self._ref_qvels[self.init_ref_idx].copy()
        qvel[6:] = qvel[6:] + self.np_random.uniform(
            low=-self._initial_state_noise_scale,
            high=self._initial_state_noise_scale,
            size=self.model.nv - 6,
        )

        self.set_state(qpos, qvel)

        observation, _ = self._get_observation()

        return observation
