"""The same green-frame task for a state teacher or a camera policy."""

from pathlib import Path
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from config import SO101_GOAL_SPEC, ControlConfig, TaskConfig
from robot.control import JointPolicyCodec, JointTargetController
from task.dr import (
    VISUAL_DR_RANGES,
    ActuatorRandomization,
    CubeDynamicsRandomization,
    VisualRandomization,
)
from task.observations import (
    DEPTH_MAX_MM,
    DEPTH_SHAPE,
    PROPRIO_DIM,
    RGB_SHAPE,
    GoalObservationEncoder,
    VisionObservation,
)
from task.world import (
    ASSETS,
    CAMERA_NAMES,
    FRAME_HEIGHT_M,
    FRAME_OUTER_HALF_M,
    RENDER_SIZES,
    World,
)

SO101_TASK = TaskConfig(initial_yaw_range_deg=5.0)
SO101_CONTROL = ControlConfig(
    fps=SO101_TASK.fps,
    max_cartesian_velocity_m_s=(0.10, 0.10, 0.10),
    joint_command_latency_s=(1 / SO101_TASK.fps,) * 5,
    gripper_command_latency_s=1 / SO101_TASK.fps,
)


class FrameEnv(gym.Env):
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
        if render_mode not in (None, "rgb_array"):
            raise ValueError(f"unsupported render mode: {render_mode}")
        if not np.isfinite(command_change_weight) or command_change_weight < 0:
            raise ValueError("command-change weight must be finite and nonnegative")

        if task.goal_type != "frame":
            raise ValueError("only green-frame placement is supported")
        if not 0 <= task.initial_yaw_range_deg <= 180:
            raise ValueError("initial yaw range must be between 0 and 180 degrees")
        self.goal_spec = SO101_GOAL_SPEC
        self.task, self.control_config = task, control
        self.render_mode = render_mode
        self.world = World(
            control,
            *image_size,
            render_enabled=render_mode == "rgb_array",
            assets_dir=assets_dir,
            robot_xml=task.robot_xml,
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
        # Two oriented rectangles are disjoint on at least one of their four edge normals.
        cube_yaw, frame_yaw = np.deg2rad(self.initial_yaws_deg)
        angles = np.array([cube_yaw, cube_yaw + np.pi / 2, frame_yaw, frame_yaw + np.pi / 2])
        axes = np.column_stack((np.cos(angles), np.sin(angles)))
        cube_half = self.world.model.geom_size[self.world.cube_geom, :2]
        clearance = np.abs(axes @ axes[:2].T) @ cube_half
        clearance += FRAME_OUTER_HALF_M * np.abs(axes @ axes[2:].T).sum(axis=1)
        return bool(np.any(np.abs(axes @ (cube[:2] - goal[:2])) > clearance))

    def _sample_task(self) -> tuple[NDArray, NDArray]:
        goal = self.np_random.uniform(self.task.goal_xyz_low_m, self.task.goal_xyz_high_m)
        goal[2] = self.task.table_goal_height_m
        for _ in range(100):
            xy = self.np_random.uniform(self.task.cube_xy_low_m, self.task.cube_xy_high_m)
            cube = np.append(xy, self.task.table_goal_height_m)
            if self._separated(cube, goal):
                return cube, goal
        raise RuntimeError("could not sample a cube outside the goal frame")

    def _fixed_task(self, options: dict[str, Any]) -> tuple[NDArray, NDArray]:
        if set(options) != {"cube_xy_m", "goal_xyz_m"}:
            raise ValueError("reset options must specify cube_xy_m and goal_xyz_m")
        cube_xy = np.asarray(options["cube_xy_m"], dtype=np.float64)
        goal = np.asarray(options["goal_xyz_m"], dtype=np.float64)
        if cube_xy.shape != (2,) or goal.shape != (3,):
            raise ValueError("cube_xy_m and goal_xyz_m must have shapes (2,) and (3,)")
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
            "goal_distance_m": error,
            "cube_position_true_m": cube,
            "goal_xyz_m": self.goal_xyz.copy(),
            "max_cube_height_m": self.max_cube_height_m,
            "cube_gripper_contact": gripper_contact,
            "elapsed_s": self.steps / self.task.fps,
        }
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
        if info is None:
            raise ValueError("frame reward requires placement info")
        success = info["is_success"]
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
        terminated = info["is_success"]
        truncated = not terminated and self.steps >= self.goal_spec.horizon
        return observation, goal_reward - cost, terminated, truncated, info

    def render(self) -> NDArray:
        return self.world.render()

    def close(self) -> None:
        self.world.close()


class VisualFrameEnv(FrameEnv):
    def __init__(
        self,
        *,
        task: TaskConfig = SO101_TASK,
        control: ControlConfig = SO101_CONTROL,
        external_camera_height_m: float | None = None,
        visual_dr: bool | dict = False,
        external_depth: bool = False,
        dynamics_dr: bool = False,
        actuator_dr: bool = False,
    ):
        self.render_sizes = RENDER_SIZES
        super().__init__(
            task=task,
            control=control,
            render_mode="rgb_array",
            image_size=self.render_sizes["external"],
            dynamics_dr=dynamics_dr,
            actuator_dr=actuator_dr,
        )
        model = self.world.model
        external_camera = model.camera(CAMERA_NAMES["external"])
        if external_camera_height_m is not None:
            external_camera.pos[2] = external_camera_height_m
        self.camera_geometry = {
            view: {
                "render_size": list(self.render_sizes[view]),
                "fovy_deg": model.camera(camera).fovy.item(),
            }
            for view, camera in CAMERA_NAMES.items()
        }
        self.camera_geometry["external"]["height_m"] = float(external_camera.pos[2])
        self.render_config = self.world.render_config()
        self.encode_actor = VisionObservation(self.control_config)
        self.external_depth = external_depth
        ranges = visual_dr if isinstance(visual_dr, dict) else VISUAL_DR_RANGES
        self.randomization = VisualRandomization(model, ranges) if visual_dr else None
        self.visual_rng = np.random.default_rng()
        actor_spaces = {
            "rgb": spaces.Box(0, 255, RGB_SHAPE, np.uint8),
            "proprio": spaces.Box(-1, 1, (PROPRIO_DIM,), np.float32),
        }
        if external_depth:
            actor_spaces["depth"] = spaces.Box(0, DEPTH_MAX_MM, DEPTH_SHAPE, np.int16)
        self.observation_space = spaces.Dict(
            {
                **self.observation_space.spaces,
                "actor": spaces.Dict(actor_spaces),
            }
        )

    def reset(self, seed=None, options=None):
        if seed is not None:
            # Keep the visual DR stream unchanged for existing evaluation seeds.
            visual_seed = np.random.SeedSequence(seed).spawn(4)[0]
            self.visual_rng = np.random.default_rng(visual_seed)
        if self.randomization is not None:
            self.randomization.reset(self.visual_rng)
        return super().reset(seed=seed, options=options)

    def _observation(self):
        observation, info = super()._observation()
        self.rgb_frames = self.world.render_views(self.render_sizes)
        frames = self.rgb_frames
        if self.external_depth:
            depth = self.world.render(
                CAMERA_NAMES["external"], self.render_sizes["external"], depth=True
            )
            frames = {**frames, "external_depth": depth}
        observation["actor"] = self.encode_actor(
            frames,
            self.world.joint_state(),
            self.encoder.command_history,
        )
        if self.randomization is not None:
            actor = observation["actor"]
            actor["rgb"] = self.randomization.apply_rgb_gain(actor["rgb"])
        return observation, info
