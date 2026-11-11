"""SO-101 goal environment with command-relative joint actions."""

from dataclasses import replace
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from agent.goal import GoalSpec
from envs.so101.config import ControlConfig, TaskConfig, VisionConfig
from envs.so101.contracts import CubeEstimate, Observation
from envs.so101.control import JointTargetController
from envs.so101.normalization import JointPolicyCodec
from envs.so101.simulation import FRAME_HEIGHT_M, FRAME_INNER_HALF_M, FRAME_OUTER_HALF_M, World
from envs.so101.vision import ColorCubeEstimator

COMMAND_HISTORY_STEPS = 2
SO101_TASK = TaskConfig(
    goal_type="frame",
    goal_xyz_low_m=(0.22, -0.04, 0.015),
    goal_xyz_high_m=(0.26, 0.04, 0.015),
    air_goal_probability=0.0,
)
SO101_GOAL_SPEC = GoalSpec(
    observation_dim=37,
    goal_dim=3,
    action_dim=6,
    horizon=round(SO101_TASK.episode_seconds * SO101_TASK.fps),
    success_radius=SO101_TASK.success_radius_m,
    terminal_success=True,
)
SO101_CONTROL = ControlConfig(
    fps=SO101_TASK.fps,
    max_cartesian_velocity_m_s=(0.10, 0.10, 0.10),
    joint_command_latency_s=(1 / SO101_TASK.fps,) * 5,
    gripper_command_latency_s=2 / SO101_TASK.fps,
)


class GoalObservationEncoder:
    """Measured state and issued commands, available in simulation and on hardware."""

    def __init__(self, fps: int):
        self.fps = fps
        self.previous_relative_position = np.zeros(3, dtype=np.float32)
        self.previous_detection = False
        self.command_history = np.zeros((COMMAND_HISTORY_STEPS, 6), dtype=np.float32)

    def reset(self, initial_command: NDArray) -> None:
        self.previous_detection = False
        self.command_history[:] = initial_command

    def record_command(self, command: NDArray) -> None:
        self.command_history[1] = self.command_history[0]
        self.command_history[0] = command

    def encode(self, sample: Observation) -> NDArray:
        cube = sample.cube.position_m
        gripper = sample.gripper_position_m
        relative = cube - gripper
        relative_velocity = (
            (relative - self.previous_relative_position) * self.fps
            if sample.cube.detected and self.previous_detection
            else np.zeros(3, dtype=np.float32)
        )
        if sample.cube.detected:
            self.previous_relative_position = relative.copy()
        self.previous_detection = sample.cube.detected
        return np.concatenate(
            (
                gripper,
                cube,
                relative,
                sample.joint_position_deg,
                sample.joint_velocity_deg_s,
                [sample.gripper_opening],
                relative_velocity,
                [float(sample.cube.detected), sample.cube.confidence],
                self.command_history.ravel(),
            ),
            dtype=np.float32,
        )


class SO101GoalEnv(gym.Env):
    """Train and evaluate bounded joint commands using state or camera estimates."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": SO101_TASK.fps}

    def __init__(
        self,
        observation_source: str = "oracle",
        image_size: tuple[int, int] = (120, 160),
        task: TaskConfig = SO101_TASK,
        control: ControlConfig = SO101_CONTROL,
        command_change_weight: float = 0.05,
    ):
        super().__init__()
        if task.fps != control.fps:
            raise ValueError("task and control fps must match")
        if round(task.episode_seconds * task.fps) != SO101_GOAL_SPEC.horizon:
            raise ValueError(f"task must use the {SO101_GOAL_SPEC.horizon}-step horizon")
        if not np.isfinite(task.success_radius_m) or task.success_radius_m <= 0:
            raise ValueError("success radius must be finite and positive")
        if observation_source not in ("vision", "oracle"):
            raise ValueError(f"unknown observation source: {observation_source}")
        if not 0.0 <= task.air_goal_probability <= 1.0:
            raise ValueError("air goal probability must be between zero and one")
        if task.air_goal_height_m[0] > task.air_goal_height_m[1]:
            raise ValueError("air goal heights must be ordered")
        if not np.isfinite(command_change_weight) or command_change_weight < 0:
            raise ValueError("command-change weight must be finite and nonnegative")

        if task.goal_type not in ("point", "frame"):
            raise ValueError(f"unknown goal type: {task.goal_type}")
        self.goal_spec = replace(
            SO101_GOAL_SPEC,
            success_radius=task.success_radius_m,
            terminal_success=task.goal_type == "frame",
        )
        self.task, self.control_config = task, control
        self.observation_source = observation_source
        self.world = World(
            control,
            *image_size,
            render_enabled=observation_source == "vision",
            with_frame=self.goal_spec.terminal_success,
        )
        self.estimator = ColorCubeEstimator(VisionConfig())
        self.joint_controller = JointTargetController(control)
        self.codec = JointPolicyCodec(control)
        self.encoder = GoalObservationEncoder(task.fps)
        self.command_change_weight = command_change_weight
        self.command_change_scale = np.r_[
            self.codec.max_delta_deg, (control.gripper_max - control.gripper_min) / 2
        ]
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

    def _separated(self, cube: NDArray, goal: NDArray) -> bool:
        if self.goal_spec.terminal_success:
            half_size = self.world.model.geom_size[self.world.cube_geom, :2]
            return bool(np.any(np.abs(cube[:2] - goal[:2]) > FRAME_OUTER_HALF_M + half_size))
        return bool(np.linalg.norm(goal - cube) >= self.task.min_start_goal_distance_m)

    def _sample_task(self) -> tuple[NDArray, NDArray]:
        if self.goal_spec.terminal_success:
            goal = self.np_random.uniform(self.task.goal_xyz_low_m, self.task.goal_xyz_high_m)
            goal[2] = self.task.table_goal_height_m
            for _ in range(100):
                xy = self.np_random.uniform(self.task.cube_xy_low_m, self.task.cube_xy_high_m)
                cube = np.append(xy, self.task.table_goal_height_m)
                if self._separated(cube, goal):
                    return cube, goal
            raise RuntimeError("could not sample a cube outside the goal frame")
        # Keep the RNG draw that preceded sampling in existing seeded rollouts.
        self.np_random.random()
        cube = np.append(
            self.np_random.uniform(self.task.cube_xy_low_m, self.task.cube_xy_high_m),
            self.task.table_goal_height_m,
        )
        for _ in range(100):
            goal = self.np_random.uniform(self.task.goal_xyz_low_m, self.task.goal_xyz_high_m)
            goal[2] = (
                self.np_random.uniform(*self.task.air_goal_height_m)
                if self.np_random.random() < self.task.air_goal_probability
                else self.task.table_goal_height_m
            )
            if np.linalg.norm(goal - cube) >= self.task.min_start_goal_distance_m:
                return cube, goal
        raise RuntimeError("could not sample a separated 3-D goal")

    def _fixed_task(self, options: dict[str, Any]) -> tuple[NDArray, NDArray]:
        if set(options) != {"cube_xy_m", "goal_xyz_m"}:
            raise ValueError("reset options must specify cube_xy_m and goal_xyz_m")
        cube_xy = np.asarray(options["cube_xy_m"], dtype=np.float64)
        goal = np.asarray(options["goal_xyz_m"], dtype=np.float64)
        if cube_xy.shape != (2,) or goal.shape != (3,):
            raise ValueError("cube_xy_m and goal_xyz_m must have shapes (2,) and (3,)")
        if self.goal_spec.terminal_success:
            if not np.isclose(goal[2], self.task.table_goal_height_m):
                raise ValueError("frame goals must be on the table")
            goal = np.r_[goal[:2], self.task.table_goal_height_m]
        if not (
            np.all(cube_xy >= self.task.cube_xy_low_m)
            and np.all(cube_xy <= self.task.cube_xy_high_m)
            and np.all(goal >= self.task.goal_xyz_low_m)
            and np.all(goal <= self.task.goal_xyz_high_m)
        ):
            raise ValueError("fixed cube or goal is outside the task workspace")
        cube = np.append(cube_xy, self.task.table_goal_height_m)
        if not self._separated(cube, goal):
            raise ValueError("fixed cube must start clear of the goal")
        return cube, goal

    def _observation(self) -> tuple[dict[str, NDArray], dict[str, Any]]:
        cube = self.world.cube_position
        estimate = (
            self.estimator.estimate(self.world.render(), self.world.camera_calibration())
            if self.observation_source == "vision"
            else CubeEstimate(cube, True, 1.0)
        )
        joints = self.world.joint_state()
        sample = Observation(
            estimate,
            joints[:5],
            self.world.joint_velocity(),
            float(joints[5]),
            self.world.gripper_position,
            self.goal_xyz,
            self.steps / self.task.fps,
        )
        error = float(np.linalg.norm(cube - self.goal_xyz))
        observation = {
            "observation": self.encoder.encode(sample),
            "achieved_goal": sample.cube.position_m.copy(),
            "desired_goal": self.goal_xyz.astype(np.float32),
        }
        contacts = self.world.cube_contacts
        gripper_contact = bool(contacts & self.world.gripper_geoms)
        info = {
            "is_success": error <= self.task.success_radius_m,
            "goal_distance_m": error,
            "cube_position_true_m": cube,
            "cube_position_estimated_m": estimate.position_m,
            "cube_detected": estimate.detected,
            "goal_xyz_m": self.goal_xyz.copy(),
            "max_cube_height_m": self.max_cube_height_m,
            "cube_gripper_contact": gripper_contact,
            "elapsed_s": self.steps / self.task.fps,
        }
        if self.goal_spec.terminal_success:
            half_extents = self.world.cube_half_extents
            inside = bool(
                np.all(
                    np.abs(cube[:2] - self.goal_xyz[:2]) + half_extents[:2] <= FRAME_INNER_HALF_M
                )
            )
            if (
                cube[2] - half_extents[2] > FRAME_HEIGHT_M
                and contacts & self.world.fixed_jaw_geoms
                and contacts & self.world.moving_jaw_geoms
            ):
                self.picked = self.carrying = True
            elif self.carrying and not gripper_contact:
                self.released_inside = inside
                self.carrying = False
            self.released_inside &= inside
            on_table = self.world.table_geom in contacts
            info.update(
                picked=self.picked,
                cube_inside_frame=inside,
                cube_on_table=on_table,
                is_success=(
                    self.released_inside
                    and on_table
                    and not gripper_contact
                    and self.world.cube_speed <= 0.01
                ),
            )
        return observation, info

    def compute_reward(
        self, achieved_goal: NDArray, desired_goal: NDArray, info: dict[str, Any] | None = None
    ) -> float | NDArray:
        if self.goal_spec.terminal_success:
            if info is None:
                raise ValueError("frame reward requires placement info")
            success = info["is_success"]
        else:
            distance = np.linalg.norm(np.asarray(achieved_goal) - np.asarray(desired_goal), axis=-1)
            success = distance <= self.goal_spec.success_radius
        reward = np.where(success, 0.0, -1.0)
        return float(reward) if reward.ndim == 0 else reward.astype(np.float32)

    def command_change_cost(self, observations: NDArray) -> float | NDArray:
        observations = np.asarray(observations, dtype=np.float64)
        change = (observations[..., 25:31] - observations[..., 31:37]) / self.command_change_scale
        cost = self.command_change_weight * np.sum(change**2, axis=-1)
        return float(cost) if cost.ndim == 0 else cost.astype(np.float32)

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, NDArray], dict[str, Any]]:
        super().reset(seed=seed)
        cube, self.goal_xyz = self._fixed_task(options) if options else self._sample_task()
        self.world.reset(cube, self.goal_xyz)
        joints = self.world.joint_state()
        self.joint_controller.reset(joints[:5])
        self.encoder.reset(joints)
        self.steps = 0
        self.picked = False
        self.carrying = False
        self.released_inside = False
        self.max_cube_height_m = float(self.world.cube_position[2])
        return self._observation()

    def step(self, action: NDArray) -> tuple[dict[str, NDArray], float, bool, bool, dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        request = self.codec.decode_action(action)
        measured = self.world.joint_state()[:5]
        command = self.joint_controller.propose(request)
        self.world.apply(command)
        self.joint_controller.commit(command.joint_target_deg)
        self.encoder.record_command(np.r_[command.joint_target_deg, command.gripper_target])
        self.steps += 1
        self.max_cube_height_m = max(self.max_cube_height_m, float(self.world.cube_position[2]))
        observation, info = self._observation()
        goal_reward = self.compute_reward(
            observation["achieved_goal"], observation["desired_goal"], info
        )
        cost = self.command_change_cost(observation["observation"])
        info.update(
            measured_joint_deg=measured,
            joint_target_deg=command.joint_target_deg,
            gripper_target=command.gripper_target,
            actuator_target_rad=self.world.data.ctrl[self.world.actuators].copy(),
            actuator_force_nm=self.world.data.actuator_force[self.world.actuators].copy(),
            goal_reward=goal_reward,
            command_change_cost=cost,
            reward_offset=-cost,
            normalized_action=action,
            raw_action=request.as_vector(),
        )
        terminated = self.goal_spec.terminal_success and info["is_success"]
        truncated = not terminated and self.steps >= self.goal_spec.horizon
        return observation, goal_reward - cost, terminated, truncated, info

    def render(self) -> NDArray:
        return self.world.render()

    def close(self) -> None:
        self.world.close()
