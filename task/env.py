"""The same green-frame task for a state teacher or a camera policy."""

from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from config import (
    CONTROLLED_PLACEMENT,
    FIXED_FRAME_GOAL_M,
    HORIZONTAL_ROLL_OFFSET_DEG,
    LEGACY_PLACEMENT,
    LEGACY_XML,
    ORDERED_PLACEMENT,
    PHASE_GOAL_SPEC,
    SO101_GOAL_SPEC,
    STATE_PHASES,
    SYSID_XML,
    TABLE_HEIGHTS_MM,
    ControlConfig,
    TaskConfig,
)
from robot.control import JointPolicyCodec, JointTargetController
from task.dr import (
    ACTUATOR_DR_RANGES,
    BASELINE_GAIN_DR,
    VISUAL_DR_RANGES,
    ActuatorRandomization,
    CubeDynamicsRandomization,
    VisualRandomization,
)
from task.observations import (
    DEPTH_MAX_MM,
    DEPTH_SHAPE,
    MASK_SHAPE,
    PROPRIO_DIM,
    RGB_SHAPE,
    GoalObservationEncoder,
    VisionObservation,
    resize_goal_mask,
)
from task.placement import ControlledPlacement
from task.stages import MAX_XY_SPEED, OPEN_MIN, PlacementProgress, grasp_windows
from task.world import (
    ASSETS,
    CAMERA_NAMES,
    FRAME_HEIGHT_M,
    FRAME_OUTER_HALF_M,
    HOME,
    RENDER_SIZES,
    SCENE_APPEARANCE,
    World,
)

SO101_TASK = TaskConfig()
ARCHIVED_TASK = TaskConfig.from_saved(
    {
        "initial_yaw_range_deg": 5.0,
        "robot_xml": SYSID_XML,
        "placement_rule": ORDERED_PLACEMENT,
    }
)
START_SIDES = ("far", "+y", "-y")
SO101_CONTROL = ControlConfig(
    fps=SO101_TASK.fps,
    max_cartesian_velocity_m_s=(0.10, 0.10, 0.10),
    joint_command_latency_s=(1 / SO101_TASK.fps,) * 5,
    gripper_command_latency_s=1 / SO101_TASK.fps,
)


def frame_side(cube_xy, frame_xy):
    """Reset regions in table coordinates (the same bands used to collect the demos)."""
    dx, dy = np.asarray(cube_xy)[:2] - np.asarray(frame_xy)[:2]
    if abs(dy) <= FRAME_OUTER_HALF_M:
        return "base" if dx < 0 else "far"
    return "+y" if dy > 0 else "-y"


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
        appearance: str = SCENE_APPEARANCE,
        dynamics_dr: bool = False,
        actuator_dr: bool | dict = False,
        observe_phase: bool = False,
        demo_stages: bool = False,
        timeout_terminal: bool = False,
        critic_finger_contacts: bool = False,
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
        if task.placement_rule not in (LEGACY_PLACEMENT, ORDERED_PLACEMENT, CONTROLLED_PLACEMENT):
            raise ValueError(f"unknown frame placement rule: {task.placement_rule}")
        if not 0 <= task.initial_yaw_range_deg <= 180:
            raise ValueError("initial yaw range must be between 0 and 180 degrees")
        if tuple(task.table_heights_mm) not in ((0,), TABLE_HEIGHTS_MM):
            raise ValueError("expected a nominal table or 0/5/10 mm table-height DR")
        if observe_phase and task.placement_rule != ORDERED_PLACEMENT:
            raise ValueError("a phase observation requires ordered placement")
        if demo_stages and task.placement_rule != CONTROLLED_PLACEMENT:
            raise ValueError("demo stage tracking is only needed with controlled placement")
        self.observe_phase = observe_phase
        # Waypoint feedback only; never a policy input or terminal rule.
        self.demo_stages = demo_stages
        self.critic_finger_contacts = critic_finger_contacts
        self.timeout_terminal = timeout_terminal  # True only for the previous finite-horizon run.
        if task.fixed_frame and (
            task.exclude_far_starts
            or tuple(task.table_heights_mm) != (0,)
            or tuple(task.goal_xyz_low_m) != FIXED_FRAME_GOAL_M
            or tuple(task.goal_xyz_high_m) != FIXED_FRAME_GOAL_M
        ):
            raise ValueError(
                "fixed frame requires a flat table, the edge-20cm goal, and far starts"
            )
        if control.link_wrist_to_pan and task.home_wrist_roll_deg != HORIZONTAL_ROLL_OFFSET_DEG:
            raise ValueError("this wrist controller requires the horizontal wrist home")
        self.goal_spec = replace(
            PHASE_GOAL_SPEC if observe_phase else SO101_GOAL_SPEC, action_dim=control.action_dim
        )
        self.task, self.control_config = task, control
        self.render_mode = render_mode
        self.world = World(
            control,
            *image_size,
            render_enabled=render_mode == "rgb_array",
            assets_dir=assets_dir,
            robot_xml=task.robot_xml,
            appearance=appearance,
        )
        self.dynamics = CubeDynamicsRandomization(self.world) if dynamics_dr else None
        self.dynamics_rng = np.random.default_rng()
        default_gains = (
            BASELINE_GAIN_DR
            if task.fixed_frame and task.robot_xml == LEGACY_XML
            else ACTUATOR_DR_RANGES
        )
        gain_ranges = actuator_dr if isinstance(actuator_dr, dict) else default_gains
        self.actuation = ActuatorRandomization(self.world, gain_ranges) if actuator_dr else None
        self.actuator_rng = np.random.default_rng()
        self.pose_rng = np.random.default_rng()
        self.table_rng = np.random.default_rng()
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
        if critic_finger_contacts:
            self.observation_space["finger_contacts"] = spaces.Box(0, 1, (2,), np.uint8)

    def _separated(self, cube: NDArray, goal: NDArray) -> bool:
        cube_yaw, frame_yaw = np.deg2rad(self.initial_yaws_deg)
        # Two oriented rectangles are disjoint on at least one of their four edge normals.
        angles = np.array([cube_yaw, cube_yaw + np.pi / 2, frame_yaw, frame_yaw + np.pi / 2])
        axes = np.column_stack((np.cos(angles), np.sin(angles)))
        cube_half = self.world.model.geom_size[self.world.cube_geom, :2]
        clearance = np.abs(axes @ axes[:2].T) @ cube_half
        clearance += FRAME_OUTER_HALF_M * np.abs(axes @ axes[2:].T).sum(axis=1)
        return bool(np.any(np.abs(axes @ (cube[:2] - goal[:2])) > clearance))

    def _sample_task(self) -> tuple[NDArray, NDArray]:
        goal = (
            np.array(FIXED_FRAME_GOAL_M)
            if self.task.fixed_frame
            else self.np_random.uniform(self.task.goal_xyz_low_m, self.task.goal_xyz_high_m)
        )
        goal[2] = self.goal_z
        side = self.np_random.choice(START_SIDES) if self.task.fixed_frame else None
        for _ in range(1000):
            xy = self.np_random.uniform(self.task.cube_xy_low_m, self.task.cube_xy_high_m)
            cube = np.append(xy, self.goal_z)
            if side is not None and frame_side(cube, goal) != side:
                continue
            if (
                not self.task.exclude_far_starts or frame_side(cube, goal) != "far"
            ) and self._separated(cube, goal):
                return cube, goal
        raise RuntimeError("could not sample a cube outside the goal frame")

    def _fixed_task(self, options: dict[str, Any]) -> tuple[NDArray, NDArray]:
        if set(options) != {"cube_xy_m", "goal_xyz_m"}:
            raise ValueError("reset options must specify cube_xy_m and goal_xyz_m")
        cube_xy = np.asarray(options["cube_xy_m"], dtype=np.float64)
        goal = np.asarray(options["goal_xyz_m"], dtype=np.float64)
        if cube_xy.shape != (2,) or goal.shape != (3,):
            raise ValueError("cube_xy_m and goal_xyz_m must have shapes (2,) and (3,)")
        nominal_z = self.task.table_goal_height_m + self.table_height_mm / 1000
        if not (np.isclose(goal[2], self.goal_z) or np.isclose(goal[2], nominal_z)):
            raise ValueError("frame goals must be on the table")
        if self.task.fixed_frame:
            if not np.allclose(goal[:2], FIXED_FRAME_GOAL_M[:2], atol=1e-7, rtol=0):
                raise ValueError("goal outside the fixed frame centre")
            goal = np.array(FIXED_FRAME_GOAL_M)
        goal = np.r_[goal[:2], self.goal_z]
        if not (
            np.all(cube_xy >= self.task.cube_xy_low_m)
            and np.all(cube_xy <= self.task.cube_xy_high_m)
            and np.all(goal[:2] >= self.task.goal_xyz_low_m[:2])
            and np.all(goal[:2] <= self.task.goal_xyz_high_m[:2])
        ):
            raise ValueError("fixed cube or goal is outside the task workspace")
        cube = np.append(cube_xy, self.goal_z)
        if self.task.fixed_frame and frame_side(cube, goal) not in START_SIDES:
            raise ValueError("cube cannot start between the base and the fixed frame")
        if self.task.exclude_far_starts and frame_side(cube, goal) == "far":
            raise ValueError("cube cannot start beyond the frame in the three-side workspace")
        if not self._separated(cube, goal):
            raise ValueError("fixed cube must start clear of the goal")
        return cube, goal

    def _observation(
        self, *, advance=False, remember=True
    ) -> tuple[dict[str, NDArray], dict[str, Any]]:
        cube = self.world.cube_position
        tcp = self.world.gripper_position
        joints = self.world.joint_state()
        error = float(np.linalg.norm(cube - self.goal_xyz))
        cube_state = cube.astype(np.float32)
        observation = {
            "observation": self.encoder.encode(
                cube_state,
                tcp.astype(np.float32),
                joints,
                self.world.joint_velocity(),
                remember=remember,
            ),
            "achieved_goal": cube_state,
            "desired_goal": self.goal_xyz.astype(np.float32),
        }
        if self.critic_finger_contacts:
            observation["finger_contacts"] = self.world.cube_finger_contacts
        contacts = self.world.cube_contacts
        gripper_contact = bool(contacts & self.world.gripper_geoms)
        info = {
            "goal_distance_m": error,
            "cube_position_true_m": cube,
            "goal_xyz_m": self.goal_xyz.copy(),
            "table_height_mm": self.table_height_mm,
            "max_cube_height_m": self.max_cube_height_m,
            "cube_gripper_contact": gripper_contact,
            "elapsed_s": self.steps / self.task.fps,
        }
        half_extents = self.world.cube_half_extents
        inside, over_frame = self.world.frame_footprint
        on_table = self.world.table_geom in contacts
        bottom = cube[2] - half_extents[2] - self.world.table_z
        if self.controlled is not None and self.progress is None:
            self.picked = bool(self.controlled.lift_tick)
            can_place = False  # The tick-level judge supplies the actual verdict below.
        elif self.progress is None:
            bilateral = bool(
                contacts & self.world.fixed_jaw_geoms and contacts & self.world.moving_jaw_geoms
            )
            self.picked |= bilateral and bottom > FRAME_HEIGHT_M
            can_place = self.picked
        else:
            p = self.progress
            if advance:
                fixed, moving = self.world.finger_geoms
                bilateral = bool(contacts & fixed and contacts & moving)
                xy_speed = np.linalg.norm(tcp[:2] - self.last_tcp_xy) * self.task.fps
                approach, at_cube = grasp_windows(self.world, tcp, cube)
                self.last_tcp_xy = tcp[:2].copy()
                close = self.encoder.command_history[0, -1] < OPEN_MIN
                p.advance(
                    self.steps,
                    aligned=approach
                    and not over_frame
                    and on_table
                    and not close
                    and joints[-1] >= OPEN_MIN,
                    at_cube=at_cube and not over_frame and (on_table or bottom <= 0.003),
                    steady=xy_speed <= MAX_XY_SPEED,
                    close=close,
                    bilateral=bilateral,
                    lifted=not on_table and bottom > FRAME_HEIGHT_M,
                    over_frame=not on_table and over_frame,
                    dropped_outside=on_table and not inside and not bilateral,
                )
            self.picked = bool(self.controlled.lift_tick) if self.controlled else p.lifted_at > 0
            can_place = p.carried
            if self.observe_phase:
                # Current phase AFTER this transition, for the NEXT action (including retries).
                observation["observation"] = np.concatenate(
                    (observation["observation"], [p.phase == label for label in STATE_PHASES]),
                    dtype=np.float32,
                )
            info.update(
                task_phase=p.phase,
                aligned_at=p.aligned_at,
                grasped_at=p.grasped_at,
                lifted_at=p.lifted_at,
                carried_at=p.carried_at,
                last_retry=p.last_retry,
            )
        info.update(
            picked=self.picked,
            cube_inside_frame=inside,
            cube_on_table=on_table,
            is_success=(
                can_place
                and inside
                and on_table
                and not gripper_contact
                and self.world.cube_speed <= 0.01
            ),
        )
        if (judge := self.controlled) is not None:
            info.update(
                is_success=bool(judge.confirm_tick),
                placement_failure=judge.failure or judge.timeout,
                lift_tick=judge.lift_tick,
                release_tick=judge.release_tick,
                landing_tick=judge.landing_tick,
                confirm_tick=judge.confirm_tick,
                release_height_m=judge.release_height,
                landing_xy_distance_m=judge.landing_xy_distance,
                physics_elapsed_s=judge.tick * self.world.model.opt.timestep,
                failure_tail_cost=judge.failure_tail(self.goal_spec.horizon - self.steps)
                if judge.failure or (self.timeout_terminal and judge.timeout)
                else 0.0,
            )
        return observation, info

    def compute_reward(
        self, achieved_goal: NDArray, desired_goal: NDArray, info: dict[str, Any] | None = None
    ) -> float | NDArray:
        if info is None:
            raise ValueError("frame reward requires placement info")
        success = info["is_success"]
        reward = np.where(success, 0.0, -1.0) - info.get("failure_tail_cost", 0.0)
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
            _, dynamics_seed, actuator_seed, pose_seed, table_seed = np.random.SeedSequence(
                seed
            ).spawn(5)
            self.dynamics_rng = np.random.default_rng(dynamics_seed)
            self.actuator_rng = np.random.default_rng(actuator_seed)
            self.pose_rng = np.random.default_rng(pose_seed)
            self.table_rng = np.random.default_rng(table_seed)
        if self.dynamics is not None:
            self.dynamics.reset(self.dynamics_rng)
        if self.actuation is not None:
            self.actuation.reset(self.actuator_rng)
        limit = self.task.initial_yaw_range_deg
        self.initial_yaws_deg = self.pose_rng.uniform(-limit, limit, size=2)
        if self.task.fixed_frame:
            self.initial_yaws_deg[1] = 0.0
        options = dict(options or {})
        heights = self.task.table_heights_mm
        height = (
            options.pop("table_height_mm")
            if "table_height_mm" in options
            else self.table_rng.choice(heights)
            if len(heights) > 1
            else heights[0]
        )
        if height not in heights:
            raise ValueError("table height outside configured reset levels")
        self.table_height_mm = int(height)
        offset = self.table_height_mm / 1000
        size = self.world.model.geom_size[self.world.cube_geom]
        self.goal_z = float(size[2]) + offset
        cube, self.goal_xyz = self._fixed_task(options) if options else self._sample_task()
        cube_yaw, frame_yaw = self.initial_yaws_deg
        home = HOME.copy()
        home[4] = self.task.home_wrist_roll_deg
        if (
            not self.control_config.joint_min_deg[4]
            <= home[4]
            <= self.control_config.joint_max_deg[4]
        ):
            raise ValueError("home wrist roll is outside the joint limits")
        self.world.reset(
            cube,
            self.goal_xyz,
            home,
            cube_yaw_deg=cube_yaw,
            frame_yaw_deg=frame_yaw,
            table_offset_m=offset,
        )
        joints = self.world.joint_state()
        self.joint_controller.reset(joints[:5])
        self.encoder.reset(joints)
        self.steps = 0
        self.picked = False
        self.controlled = (
            ControlledPlacement(self.world, self.goal_spec.horizon)
            if self.task.placement_rule == CONTROLLED_PLACEMENT
            else None
        )
        track_stages = self.demo_stages or self.task.placement_rule == ORDERED_PLACEMENT
        self.progress = PlacementProgress() if track_stages else None
        self.last_tcp_xy = self.world.gripper_position[:2]
        self.max_cube_height_m = float(self.world.cube_position[2] - self.world.table_z)
        observation, info = self._observation()
        info.update(cube_yaw_deg=float(cube_yaw), frame_yaw_deg=float(frame_yaw))
        return observation, info

    def step(
        self, action: NDArray, *, end_of_actions=False
    ) -> tuple[dict[str, NDArray], float, bool, bool, dict[str, Any]]:
        judge = self.controlled
        if judge is not None and judge.done:
            raise RuntimeError("episode finished; reset before issuing another action")
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        request = self.codec.decode_action(action)
        measured = self.world.joint_state()[:5]
        command = self.joint_controller.propose(request)
        if judge is None:
            self.world.apply(command)
        else:
            judge.advance(self.world, command)
        self.joint_controller.commit(command.joint_target_deg)
        self.encoder.record_command(np.r_[command.joint_target_deg, command.gripper_target])
        self.steps += 1
        cutoff_obs = None
        if (
            judge is not None
            and not judge.done
            and (end_of_actions or self.steps == self.goal_spec.horizon)
        ):
            # Only the outcome can change during verification. If the hold times out,
            # bootstrap from the last real action, not a passive frame or a reset.
            if not self.timeout_terminal:
                cutoff_obs, _ = self._observation(remember=False)
            while not judge.done:
                judge.advance(self.world, command, passive=True)
        self.max_cube_height_m = max(
            self.max_cube_height_m, float(self.world.cube_position[2] - self.world.table_z)
        )
        observation, info = self._observation(advance=True)
        if judge is not None and judge.timeout and cutoff_obs is not None:
            observation = cutoff_obs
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
        if judge is None:
            terminated = info["is_success"]
            truncated = not terminated and self.steps >= self.goal_spec.horizon
        else:
            truncated = bool(judge.timeout) and not self.timeout_terminal
            terminated = judge.done and not truncated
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
        appearance: str = SCENE_APPEARANCE,
        visual_dr: bool | dict = False,
        external_depth: bool = False,
        goal_mask: bool = False,
        dynamics_dr: bool = False,
        actuator_dr: bool | dict = False,
        timeout_terminal: bool = False,
        critic_finger_contacts: bool = False,
    ):
        self.render_sizes = RENDER_SIZES
        super().__init__(
            task=task,
            control=control,
            render_mode="rgb_array",
            image_size=self.render_sizes["external"],
            appearance=appearance,
            dynamics_dr=dynamics_dr,
            actuator_dr=actuator_dr,
            timeout_terminal=timeout_terminal,
            critic_finger_contacts=critic_finger_contacts,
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
        self.goal_mask = goal_mask
        self._episode_mask = None
        ranges = visual_dr if isinstance(visual_dr, dict) else VISUAL_DR_RANGES
        self.randomization = VisualRandomization(model, ranges) if visual_dr else None
        self.visual_rng = np.random.default_rng()
        actor_spaces = {
            "rgb": spaces.Box(0, 255, RGB_SHAPE, np.uint8),
            "proprio": spaces.Box(-1, 1, (PROPRIO_DIM,), np.float32),
        }
        if external_depth:
            actor_spaces["depth"] = spaces.Box(0, DEPTH_MAX_MM, DEPTH_SHAPE, np.int16)
        if goal_mask:
            actor_spaces["goal_mask"] = spaces.Box(0, 1, MASK_SHAPE, np.uint8)
        self.observation_space = spaces.Dict(
            {
                **self.observation_space.spaces,
                "actor": spaces.Dict(actor_spaces),
            }
        )

    def reset(self, seed=None, options=None):
        self._episode_mask = None
        if seed is not None:
            # Keep the visual DR stream unchanged for existing evaluation seeds.
            visual_seed = np.random.SeedSequence(seed).spawn(4)[0]
            self.visual_rng = np.random.default_rng(visual_seed)
        if self.randomization is not None:
            self.randomization.reset(self.visual_rng)
        return super().reset(seed=seed, options=options)

    def _observation(self, *, advance=False, remember=True):
        observation, info = super()._observation(advance=advance, remember=remember)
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
        if self.goal_mask:
            if self._episode_mask is None:
                native = self.world.external_goal_mask(self.render_sizes["external"])
                self._episode_mask = resize_goal_mask(native)
                if not self._episode_mask.any():
                    raise ValueError("empty goal mask after external RGB crop")
            observation["actor"]["goal_mask"] = self._episode_mask.copy()
        if self.randomization is not None:
            actor = observation["actor"]
            actor["rgb"] = self.randomization.apply_rgb_gain(actor["rgb"])
        return observation, info
