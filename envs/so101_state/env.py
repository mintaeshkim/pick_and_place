"""SO-101 goal environment with command-relative joint actions."""

from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from agent.goal import GoalSpec
from envs.so101_state.config import COMMAND_HISTORY_STEPS, ControlConfig, TaskConfig
from envs.so101_state.control import JointTargetController
from envs.so101_state.normalization import JointPolicyCodec
from envs.so101_state.randomization import ActuatorRandomization, CubeDynamicsRandomization
from envs.so101_state.simulation import (
    ASSETS,
    FRAME_HEIGHT_M,
    FRAME_OUTER_HALF_M,
    World,
)

SO101_TASK = TaskConfig(
    goal_type="frame",
    initial_yaw_range_deg=5.0,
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
    gripper_command_latency_s=1 / SO101_TASK.fps,
)


class GoalObservationEncoder:
    """State baseline observation layout, including the issued command history."""

    def __init__(self, fps: int):
        self.fps = fps
        self.previous_relative_position: NDArray | None = None
        self.command_history = np.zeros((COMMAND_HISTORY_STEPS, 6), dtype=np.float32)

    def reset(self, initial_command: NDArray) -> None:
        self.previous_relative_position = None
        self.command_history[:] = initial_command

    def record_command(self, command: NDArray) -> None:
        self.command_history[1] = self.command_history[0]
        self.command_history[0] = command

    def encode(
        self, cube: NDArray, gripper: NDArray, joints: NDArray, velocities: NDArray
    ) -> NDArray:
        relative = cube - gripper
        relative_velocity = (
            (relative - self.previous_relative_position) * self.fps
            if self.previous_relative_position is not None
            else np.zeros(3, dtype=np.float32)
        )
        self.previous_relative_position = relative
        return np.concatenate(
            (
                gripper,
                cube,
                relative,
                joints[:5],
                velocities,
                joints[5:6],
                relative_velocity,
                [1.0, 1.0],  # Constant detection fields in the state checkpoint contract.
                self.command_history.ravel(),
            ),
            dtype=np.float32,
        )


class SO101GoalEnv(gym.Env):
    """Train and evaluate bounded joint commands using simulator state."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": SO101_TASK.fps}

    def __init__(
        self,
        task: TaskConfig = SO101_TASK,
        control: ControlConfig = SO101_CONTROL,
        command_change_weight: float = 0.05,
        *,
        render_mode: str | None = None,
        image_size: tuple[int, int] = (120, 160),
        assets_dir: Path = ASSETS,
        dynamics_dr: bool = False,
        actuator_dr: bool = False,
    ):
        super().__init__()
        if task.fps != control.fps:
            raise ValueError("task and control fps must match")
        if round(task.episode_seconds * task.fps) != SO101_GOAL_SPEC.horizon:
            raise ValueError(f"task must use the {SO101_GOAL_SPEC.horizon}-step horizon")
        if not np.isfinite(task.success_radius_m) or task.success_radius_m <= 0:
            raise ValueError("success radius must be finite and positive")
        if render_mode not in (None, "rgb_array"):
            raise ValueError(f"unsupported render mode: {render_mode}")
        if not 0.0 <= task.air_goal_probability <= 1.0:
            raise ValueError("air goal probability must be between zero and one")
        if task.air_goal_height_m[0] > task.air_goal_height_m[1]:
            raise ValueError("air goal heights must be ordered")
        if not np.isfinite(command_change_weight) or command_change_weight < 0:
            raise ValueError("command-change weight must be finite and nonnegative")

        if task.goal_type not in ("point", "frame"):
            raise ValueError(f"unknown goal type: {task.goal_type}")
        if not 0 <= task.initial_yaw_range_deg <= 180:
            raise ValueError("initial yaw range must be between 0 and 180 degrees")
        self.goal_spec = replace(
            SO101_GOAL_SPEC,
            success_radius=task.success_radius_m,
            terminal_success=task.goal_type == "frame",
        )
        self.task, self.control_config = task, control
        self.render_mode = render_mode
        self.world = World(
            control,
            *image_size,
            render_enabled=render_mode == "rgb_array",
            with_frame=self.goal_spec.terminal_success,
            assets_dir=assets_dir,
        )
        self.dynamics = CubeDynamicsRandomization(self.world) if dynamics_dr else None
        self.dynamics_rng = np.random.default_rng()
        self.actuation = ActuatorRandomization(self.world) if actuator_dr else None
        self.actuator_rng = np.random.default_rng()
        self.pose_rng = np.random.default_rng()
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
            # Two oriented rectangles are disjoint on at least one of their four edge normals.
            cube_yaw, frame_yaw = np.deg2rad(self.initial_yaws_deg)
            angles = np.array([cube_yaw, cube_yaw + np.pi / 2, frame_yaw, frame_yaw + np.pi / 2])
            axes = np.column_stack((np.cos(angles), np.sin(angles)))
            cube_half = self.world.model.geom_size[self.world.cube_geom, :2]
            clearance = np.abs(axes @ axes[:2].T) @ cube_half
            clearance += FRAME_OUTER_HALF_M * np.abs(axes @ axes[2:].T).sum(axis=1)
            return bool(np.any(np.abs(axes @ (cube[:2] - goal[:2])) > clearance))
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
        error = float(np.linalg.norm(cube - self.goal_xyz))
        cube_state = cube.astype(np.float32)
        observation = {
            "observation": self.encoder.encode(
                cube_state,
                self.world.gripper_position.astype(np.float32),
                self.world.joint_state(),
                self.world.joint_velocity(),
            ),
            "achieved_goal": cube_state,
            "desired_goal": self.goal_xyz.astype(np.float32),
        }
        contacts = self.world.cube_contacts
        gripper_contact = bool(contacts & self.world.gripper_geoms)
        info = {
            "is_success": error <= self.task.success_radius_m,
            "goal_distance_m": error,
            "cube_position_true_m": cube,
            "goal_xyz_m": self.goal_xyz.copy(),
            "max_cube_height_m": self.max_cube_height_m,
            "cube_gripper_contact": gripper_contact,
            "elapsed_s": self.steps / self.task.fps,
        }
        if self.goal_spec.terminal_success:
            half_extents = self.world.cube_half_extents
            inside = self.world.cube_inside_frame
            if (
                cube[2] - half_extents[2] > FRAME_HEIGHT_M
                and contacts & self.world.fixed_jaw_geoms
                and contacts & self.world.moving_jaw_geoms
            ):
                self.picked = True
            on_table = self.world.table_geom in contacts
            info.update(
                picked=self.picked,
                cube_inside_frame=inside,
                cube_on_table=on_table,
                is_success=(
                    self.picked
                    and inside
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
        if seed is not None:
            # Use the same independent physics streams as the visual environment.
            _, dynamics_seed, actuator_seed, pose_seed = np.random.SeedSequence(seed).spawn(4)
            self.dynamics_rng = np.random.default_rng(dynamics_seed)
            self.actuator_rng = np.random.default_rng(actuator_seed)
            self.pose_rng = np.random.default_rng(pose_seed)
        if self.dynamics is not None:
            self.dynamics.reset(self.dynamics_rng)
        if self.actuation is not None:
            self.actuation.reset(self.actuator_rng)
        limit = self.task.initial_yaw_range_deg
        self.initial_yaws_deg = self.pose_rng.uniform(-limit, limit, size=2)
        cube, self.goal_xyz = self._fixed_task(options) if options else self._sample_task()
        cube_yaw, frame_yaw = self.initial_yaws_deg
        self.world.reset(cube, self.goal_xyz, cube_yaw_deg=cube_yaw, frame_yaw_deg=frame_yaw)
        joints = self.world.joint_state()
        self.joint_controller.reset(joints[:5])
        self.encoder.reset(joints)
        self.steps = 0
        self.picked = False
        self.max_cube_height_m = float(self.world.cube_position[2])
        observation, info = self._observation()
        info.update(cube_yaw_deg=float(cube_yaw), frame_yaw_deg=float(frame_yaw))
        return observation, info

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
