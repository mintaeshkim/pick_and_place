"""SO-101 MuJoCo task with the official Fetch learning contract."""

from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from agent.goal import GoalSpec
from so101.config import ControlConfig, TaskConfig
from so101.env import HOME, PickAndPlaceEnv

SO101_PARITY_SPEC = GoalSpec()
ACTION_SCALE_M = 0.05
FINGER_RANGE_M = 0.025
MIN_OBJECT_GRIPPER_DISTANCE_M = 0.10

PARITY_TASK = TaskConfig(
    fps=25,
    episode_seconds=SO101_PARITY_SPEC.horizon / 25,
    cube_xy_low_m=(0.16, -0.12),
    cube_xy_high_m=(0.30, 0.12),
    goal_xyz_low_m=(0.16, -0.12, 0.015),
    goal_xyz_high_m=(0.30, 0.12, 0.20),
    air_goal_probability=0.5,
    air_goal_height_m=(0.05, 0.20),
    table_goal_height_m=0.015,
    min_start_goal_distance_m=0.0,
    success_radius_m=SO101_PARITY_SPEC.success_radius,
)


def _quaternion_to_euler(quaternion: NDArray) -> NDArray:
    w, x, y, z = np.asarray(quaternion, dtype=np.float64)
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([roll, pitch, yaw], dtype=np.float32)


class SO101FetchParityEnv(gym.Env):
    """Keep only the robot difference while matching Fetch SAC+HER inputs and timing."""

    metadata: ClassVar = {"render_modes": [], "render_fps": 25}

    def __init__(self):
        super().__init__()
        self.base = PickAndPlaceEnv(
            task=PARITY_TASK,
            control=ControlConfig(fps=PARITY_TASK.fps),
            observation_source="oracle",
            include_pixels=False,
        )
        self.goal_spec = SO101_PARITY_SPEC
        self.action_space = spaces.Box(-1.0, 1.0, (self.goal_spec.action_dim,), np.float32)
        self.observation_space = spaces.Dict(
            {
                "observation": spaces.Box(
                    -np.inf, np.inf, (self.goal_spec.observation_dim,), np.float32
                ),
                "achieved_goal": spaces.Box(
                    -np.inf, np.inf, (self.goal_spec.goal_dim,), np.float32
                ),
                "desired_goal": spaces.Box(-np.inf, np.inf, (self.goal_spec.goal_dim,), np.float32),
            }
        )
        self.base.world.grasp_center(HOME)
        self.home_gripper_xy = self.base.world.gripper_position[:2].copy()
        self.previous_gripper_position = np.zeros(3)
        self.previous_finger_position = 0.0

    def _sample_task(self) -> tuple[NDArray, NDArray]:
        for _ in range(1_000):
            cube_xy = self.np_random.uniform(PARITY_TASK.cube_xy_low_m, PARITY_TASK.cube_xy_high_m)
            if np.linalg.norm(cube_xy - self.home_gripper_xy) >= MIN_OBJECT_GRIPPER_DISTANCE_M:
                break
        else:
            raise RuntimeError("could not sample a Fetch-style cube position")

        goal = np.empty(3, dtype=np.float64)
        goal[:2] = self.np_random.uniform(
            PARITY_TASK.goal_xyz_low_m[:2], PARITY_TASK.goal_xyz_high_m[:2]
        )
        goal[2] = (
            self.np_random.uniform(*PARITY_TASK.air_goal_height_m)
            if self.np_random.random() < PARITY_TASK.air_goal_probability
            else PARITY_TASK.table_goal_height_m
        )
        return cube_xy, goal

    def _finger_position(self) -> float:
        opening = float(self.base.world.joint_state()[5])
        return float(np.clip(opening / 100.0, 0.0, 1.0) * FINGER_RANGE_M)

    def _observation(self) -> dict[str, NDArray]:
        world = self.base.world
        gripper = world.gripper_position
        cube = world.cube_position
        finger = self._finger_position()
        dt = 1.0 / PARITY_TASK.fps
        object_velocity = world.data.qvel[world.cube_dadr : world.cube_dadr + 3] * dt
        object_angular_velocity = world.data.qvel[world.cube_dadr + 3 : world.cube_dadr + 6] * dt
        gripper_velocity = gripper - self.previous_gripper_position
        finger_velocity = finger - self.previous_finger_position
        quaternion = world.data.qpos[world.cube_qadr + 3 : world.cube_qadr + 7]
        # Fetch layout: gripper xyz, object xyz, relative xyz, two finger positions,
        # object rotation/linear/angular velocity, gripper xyz velocity, two finger velocities.
        state = np.concatenate(
            (
                gripper,
                cube,
                cube - gripper,
                [finger, finger],
                _quaternion_to_euler(quaternion),
                object_velocity,
                object_angular_velocity,
                gripper_velocity,
                [finger_velocity, finger_velocity],
            ),
            dtype=np.float32,
        )
        self.previous_gripper_position = gripper.copy()
        self.previous_finger_position = finger
        return {
            "observation": state,
            "achieved_goal": cube.astype(np.float32),
            "desired_goal": self.base.goal_xyz.astype(np.float32),
        }

    def compute_reward(self, achieved_goal: NDArray, desired_goal: NDArray) -> float | NDArray:
        distance = np.linalg.norm(np.asarray(achieved_goal) - np.asarray(desired_goal), axis=-1)
        reward = np.where(distance <= self.goal_spec.success_radius, 0.0, -1.0)
        return float(reward) if reward.ndim == 0 else reward.astype(np.float32)

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, NDArray], dict[str, Any]]:
        super().reset(seed=seed)
        if options is None:
            cube_xy, goal = self._sample_task()
            options = {"cube_xy_m": cube_xy, "goal_xyz_m": goal}
        _, info = self.base.reset(seed=seed, options=options)
        self.previous_gripper_position = self.base.world.gripper_position.copy()
        self.previous_finger_position = self._finger_position()
        return self._observation(), info

    def step(self, action: NDArray) -> tuple[dict[str, NDArray], float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (self.goal_spec.action_dim,):
            raise ValueError(f"action must have shape ({self.goal_spec.action_dim},)")
        action = np.clip(action, -1.0, 1.0)
        raw_action = np.append(
            action[:3] * ACTION_SCALE_M,
            50.0 * (action[3] + 1.0),
        ).astype(np.float32)
        _, _, terminated, truncated, info = self.base.step(raw_action)
        observation = self._observation()
        reward = self.compute_reward(observation["achieved_goal"], observation["desired_goal"])
        info["parity_action"] = action.copy()
        info["raw_action"] = raw_action
        return observation, reward, terminated, truncated, info

    def close(self) -> None:
        self.base.close()
