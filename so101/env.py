"""Single-cube vision-based SO-101 3-D transport environment."""

from collections import deque
from pathlib import Path
from typing import Any, ClassVar, Literal, cast

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from so101.config import ControlConfig, ResetConfig, TaskConfig, VisionConfig
from so101.contracts import (
    ARM_JOINTS,
    CartesianAction,
    CubeEstimate,
    JointAction,
    Observation,
)
from so101.control import JointCommand, JointTarget, JointTargetController, direct_joint_target
from so101.controller import CartesianController
from so101.vision import CameraCalibration, ColorCubeEstimator

ASSETS = Path(__file__).parent / "assets"
HOME = np.array([0.0, -43.0, 38.0, 55.0, 0.0, 30.0], dtype=np.float64)
ALL_JOINTS = (*ARM_JOINTS, "gripper")
RESET_STAGES = ("grasped", "grasp_ready", "pregrasp", "full")
ResetStage = Literal["grasped", "grasp_ready", "pregrasp", "full"]
ObservationSource = Literal["vision", "oracle"]
ActionMode = Literal["cartesian", "joint"]


def build_model() -> mujoco.MjModel:
    scene = mujoco.MjSpec.from_file(str(ASSETS / "scene.xml"))
    arm = mujoco.MjSpec.from_file(str(ASSETS / "robotstudio_so101" / "so101.xml"))
    scene.attach(arm, site="so101_mount", prefix="")
    return scene.compile()


class _World:
    def __init__(
        self,
        control: ControlConfig,
        height: int,
        width: int,
        render_enabled: bool = True,
    ):
        self.model = build_model()
        self.substeps = max(1, round(1 / (control.fps * self.model.opt.timestep)))
        self.model.opt.timestep = 1 / (control.fps * self.substeps)
        self.data = mujoco.MjData(self.model)
        self.renderer = (
            mujoco.Renderer(self.model, height=height, width=width) if render_enabled else None
        )
        self.height, self.width = height, width

        self.joints = np.array([self.model.joint(name).id for name in ALL_JOINTS])
        self.qadr = self.model.jnt_qposadr[self.joints]
        self.dadr = self.model.jnt_dofadr[self.joints]
        self.actuators = np.array([self.model.actuator(name).id for name in ALL_JOINTS])
        self.position_low, self.position_high = self.model.actuator_ctrlrange[
            self.actuators
        ].T.copy()
        self.cube_body = self.model.body("cube").id
        self.cube_geom = self.model.geom("cube_geom").id
        self.cube_qadr = self.model.joint("cube_free").qposadr[0]
        self.cube_dadr = self.model.joint("cube_free").dofadr[0]
        self.goal_site = self.model.site("goal").id
        self.gripper_site = self.model.site("gripperframe").id
        self.camera = self.model.camera("scene_camera").id
        self.fixed_jaw = self.model.geom("fixed_jaw_box4").id
        self.moving_jaw = self.model.geom("moving_jaw_box2").id
        gripper_body = self.model.body("gripper").id

        def belongs_to_gripper(body: int) -> bool:
            while body:
                if body == gripper_body:
                    return True
                body = int(self.model.body_parentid[body])
            return False

        self.gripper_geoms = {
            geom
            for geom in range(self.model.ngeom)
            if belongs_to_gripper(int(self.model.geom_bodyid[geom]))
        }
        latencies = (*control.joint_command_latency_s, control.gripper_command_latency_s)
        self.command_delay_steps = [int(np.ceil(delay * control.fps)) for delay in latencies]
        self.command_queues: list[deque[float]] = []

    def reset(
        self,
        cube_position: NDArray,
        goal_xyz: NDArray,
        joint_state: NDArray = HOME,
        settle_steps: int = 0,
    ) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qadr] = self.to_mujoco(joint_state)
        self.data.ctrl[self.actuators] = self.data.qpos[self.qadr]
        self.data.qpos[self.cube_qadr : self.cube_qadr + 7] = [*cube_position, 1, 0, 0, 0]
        self.model.site_pos[self.goal_site] = goal_xyz
        mujoco.mj_forward(self.model, self.data)
        initial_goal = self.data.qpos[self.qadr].copy()
        self.data.ctrl[self.actuators] = initial_goal
        self.command_queues = [
            deque([float(value)] * delay)
            for value, delay in zip(initial_goal, self.command_delay_steps, strict=True)
        ]
        if settle_steps:
            mujoco.mj_step(self.model, self.data, nstep=self.substeps * settle_steps)

    def grasp_center(self, joint_state: NDArray) -> NDArray:
        self.data.qpos[self.qadr] = self.to_mujoco(joint_state)
        mujoco.mj_forward(self.model, self.data)
        return 0.5 * (self.data.geom_xpos[self.fixed_jaw] + self.data.geom_xpos[self.moving_jaw])

    def to_mujoco(self, joint_state: NDArray) -> NDArray:
        values = np.deg2rad(np.asarray(joint_state, dtype=np.float64))
        values[5] = self.position_low[5] + joint_state[5] / 100.0 * (
            self.position_high[5] - self.position_low[5]
        )
        return np.clip(values, self.position_low, self.position_high)

    def joint_state(self) -> NDArray:
        values = np.rad2deg(self.data.qpos[self.qadr])
        values[5] = (
            (self.data.qpos[self.qadr[5]] - self.position_low[5])
            / (self.position_high[5] - self.position_low[5])
            * 100.0
        )
        return values.astype(np.float32)

    def joint_velocity(self) -> NDArray:
        return np.rad2deg(self.data.qvel[self.dadr[:5]]).astype(np.float32)

    def apply(self, command: JointTarget | JointCommand) -> None:
        target = np.append(command.joint_target_deg, command.gripper_target)
        desired = self.to_mujoco(target)
        delayed = np.empty(6)
        for index, (queue, value) in enumerate(zip(self.command_queues, desired, strict=True)):
            queue.append(float(value))
            delayed[index] = queue.popleft()
        self.data.ctrl[self.actuators] = delayed
        mujoco.mj_step(self.model, self.data, nstep=self.substeps)

    def render(self) -> NDArray:
        if self.renderer is None:
            raise RuntimeError("rendering is disabled for this environment")
        self.renderer.update_scene(self.data, camera=self.camera)
        return self.renderer.render().copy()

    def camera_calibration(self) -> CameraCalibration:
        fovy = np.deg2rad(self.model.cam_fovy[self.camera])
        focal = 0.5 * self.height / np.tan(0.5 * fovy)
        intrinsic = np.array(
            [[focal, 0, self.width / 2], [0, focal, self.height / 2], [0, 0, 1]],
            dtype=np.float64,
        )
        rotation = self.data.cam_xmat[self.camera].reshape(3, 3)
        camera_to_world = np.eye(4)
        camera_to_world[:3, :3] = np.column_stack(
            (rotation[:, 0], -rotation[:, 1], -rotation[:, 2])
        )
        camera_to_world[:3, 3] = self.data.cam_xpos[self.camera]
        return CameraCalibration(intrinsic, camera_to_world)

    @property
    def cube_position(self) -> NDArray:
        return self.data.xpos[self.cube_body].copy()

    @property
    def gripper_position(self) -> NDArray:
        return self.data.site_xpos[self.gripper_site].copy()

    @property
    def cube_speed(self) -> float:
        return float(np.linalg.norm(self.data.qvel[self.cube_dadr : self.cube_dadr + 3]))

    @property
    def cube_gripper_contact(self) -> bool:
        for contact in self.data.contact[: self.data.ncon]:
            if contact.geom1 == self.cube_geom and contact.geom2 in self.gripper_geoms:
                return True
            if contact.geom2 == self.cube_geom and contact.geom1 in self.gripper_geoms:
                return True
        return False

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()


class PickAndPlaceEnv(gym.Env):
    """Move one cube to a random 3-D goal with sparse, HER-compatible reward."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        task: TaskConfig | None = None,
        control: ControlConfig | None = None,
        vision: VisionConfig | None = None,
        reset_config: ResetConfig | None = None,
        image_size: tuple[int, int] = (480, 640),
        observation_source: ObservationSource = "vision",
        include_pixels: bool = True,
        action_mode: ActionMode = "cartesian",
    ):
        super().__init__()
        task = task or TaskConfig()
        control = control or ControlConfig()
        vision = vision or VisionConfig()
        reset_config = reset_config or ResetConfig()
        if task.fps != control.fps:
            raise ValueError("task and control fps must match")
        if observation_source not in ("vision", "oracle"):
            raise ValueError(f"unknown observation source: {observation_source}")
        if not 0.0 <= task.air_goal_probability <= 1.0:
            raise ValueError("air goal probability must be between zero and one")
        if task.air_goal_height_m[0] > task.air_goal_height_m[1]:
            raise ValueError("air goal heights must be ordered")
        if action_mode not in ("cartesian", "joint"):
            raise ValueError(f"unknown action mode: {action_mode}")
        self.task, self.control_config, self.action_mode = task, control, action_mode
        self.set_reset_distribution(reset_config)
        self.observation_source, self.include_pixels = observation_source, include_pixels
        self.world = _World(
            control,
            *image_size,
            render_enabled=observation_source == "vision" or include_pixels,
        )
        self.estimator = ColorCubeEstimator(vision)
        self.controller = (
            CartesianController(self.world.model, control) if action_mode == "cartesian" else None
        )
        self.joint_controller = (
            JointTargetController(control)
            if action_mode == "joint" and control.joint_delta_reference == "command"
            else None
        )
        self.goal_xyz = np.zeros(3)
        self.reset_stage: ResetStage = "full"
        self.steps = 0
        self.max_cube_height_m = 0.0
        self.last_command: JointTarget | JointCommand | None = None
        self.last_ik_position_error_m = 0.0
        self.last_ik_joint_scale = 1.0
        self.last_requested_action: CartesianAction | JointAction | None = None
        self.last_ik_action: JointAction | None = None

        max_delta = (
            np.asarray(control.max_cartesian_velocity_m_s) / control.fps
            if action_mode == "cartesian"
            else np.rad2deg(control.max_joint_delta_rad)
        )
        self.action_space = spaces.Box(
            np.append(-max_delta, control.gripper_min).astype(np.float32),
            np.append(max_delta, control.gripper_max).astype(np.float32),
        )
        observation_spaces: dict[str, spaces.Space] = {
            "state": spaces.Box(-np.inf, np.inf, (Observation.SIZE,), dtype=np.float32)
        }
        if include_pixels:
            observation_spaces["pixels"] = spaces.Box(0, 255, (*image_size, 3), dtype=np.uint8)
        self.observation_space = spaces.Dict(observation_spaces)

    def set_reset_distribution(self, config: ResetConfig) -> None:
        weights = np.asarray(config.stage_weights, dtype=np.float64)
        if weights.shape != (4,) or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("reset stage weights must be four non-negative values")
        if config.air_goal_probability is not None and not (
            0.0 <= config.air_goal_probability <= 1.0
        ):
            raise ValueError("reset air-goal probability must be between zero and one")
        for interval in (
            config.grasped_height_m,
            config.grasp_ready_height_m,
            config.pregrasp_height_m,
        ):
            if interval[0] < self.task.table_goal_height_m or interval[1] < interval[0]:
                raise ValueError("reset height intervals must be ordered and above the table")
        self.reset_config = config
        self.reset_probabilities = weights / weights.sum()

    def _sample_goal(self, cube: NDArray) -> NDArray:
        air_probability = self.reset_config.air_goal_probability
        air_probability = (
            self.task.air_goal_probability if air_probability is None else air_probability
        )
        for _ in range(100):
            goal = self.np_random.uniform(self.task.goal_xyz_low_m, self.task.goal_xyz_high_m)
            goal[2] = (
                self.np_random.uniform(*self.task.air_goal_height_m)
                if self.np_random.random() < air_probability
                else self.task.table_goal_height_m
            )
            if np.linalg.norm(goal - cube) >= self.task.min_start_goal_distance_m:
                return goal
        raise RuntimeError("could not sample a separated 3-D goal")

    def _sample_task(self) -> tuple[NDArray, NDArray]:
        cube = np.append(
            self.np_random.uniform(self.task.cube_xy_low_m, self.task.cube_xy_high_m),
            self.task.table_goal_height_m,
        )
        return cube, self._sample_goal(cube)

    def _sample_arm_pose(self, stage: ResetStage) -> tuple[NDArray, NDArray]:
        height_range = {
            "grasped": self.reset_config.grasped_height_m,
            "grasp_ready": self.reset_config.grasp_ready_height_m,
            "pregrasp": self.reset_config.pregrasp_height_m,
        }[stage]
        elbow_high = {"grasped": 30.0, "grasp_ready": 40.0, "pregrasp": 16.0}[stage]
        for _ in range(200):
            shoulder_pan = self.np_random.uniform(-25.0, 25.0)
            shoulder_lift = self.np_random.uniform(-10.0, -3.0)
            elbow_flex = self.np_random.uniform(10.0, elbow_high)
            wrist_flex = 90.0 - shoulder_lift - elbow_flex
            closed = np.array(
                [
                    shoulder_pan,
                    shoulder_lift,
                    elbow_flex,
                    wrist_flex,
                    0.0,
                    self.reset_config.grasped_gripper_opening,
                ]
            )
            center = self.world.grasp_center(closed)
            if (
                np.all(center[:2] >= self.task.cube_xy_low_m)
                and np.all(center[:2] <= self.task.cube_xy_high_m)
                and height_range[0] <= center[2] <= height_range[1]
            ):
                joints = closed.copy()
                if stage in ("grasp_ready", "pregrasp"):
                    joints[5] = self.reset_config.pregrasp_gripper_opening
                return joints, center
        raise RuntimeError(f"could not sample a valid {stage} arm pose")

    def _sample_reset(self, stage: ResetStage) -> tuple[NDArray, NDArray, NDArray, int]:
        if stage == "full":
            cube, goal = self._sample_task()
            return cube, goal, HOME.copy(), 0
        joints, center = self._sample_arm_pose(stage)
        cube = (
            center if stage == "grasped" else np.append(center[:2], self.task.table_goal_height_m)
        )
        return cube, self._sample_goal(cube), joints, 5 if stage == "grasped" else 0

    def _reset_spec(
        self, options: dict[str, Any]
    ) -> tuple[NDArray, NDArray, NDArray, int, ResetStage]:
        if not options:
            stage = cast(
                ResetStage, str(self.np_random.choice(RESET_STAGES, p=self.reset_probabilities))
            )
            cube, goal, joints, settle_steps = self._sample_reset(stage)
            return cube, goal, joints, settle_steps, stage
        if set(options) == {"stage"}:
            requested = str(options["stage"])
            if requested not in RESET_STAGES:
                raise ValueError(f"unknown reset stage: {requested}")
            stage = cast(ResetStage, requested)
            cube, goal, joints, settle_steps = self._sample_reset(stage)
            return cube, goal, joints, settle_steps, stage
        if set(options) != {"cube_xy_m", "goal_xyz_m"}:
            raise ValueError("reset options must select a stage or fixed cube and goal coordinates")
        cube_xy = np.asarray(options["cube_xy_m"], dtype=np.float64)
        goal = np.asarray(options["goal_xyz_m"], dtype=np.float64)
        cube = np.append(cube_xy, self.task.table_goal_height_m)
        if cube_xy.shape != (2,) or goal.shape != (3,):
            raise ValueError("cube_xy_m and goal_xyz_m must have shapes (2,) and (3,)")
        if not (
            np.all(cube_xy >= self.task.cube_xy_low_m)
            and np.all(cube_xy <= self.task.cube_xy_high_m)
            and np.all(goal >= self.task.goal_xyz_low_m)
            and np.all(goal <= self.task.goal_xyz_high_m)
        ):
            raise ValueError("fixed cube or goal is outside the task workspace")
        if np.linalg.norm(goal - cube) < self.task.min_start_goal_distance_m:
            raise ValueError("fixed cube and goal are too close")
        return cube, goal, HOME.copy(), 0, "full"

    def _observation(self) -> tuple[dict[str, NDArray], Observation]:
        image = self.world.render() if self.observation_source == "vision" else None
        estimate = (
            self.estimator.estimate(image, self.world.camera_calibration())
            if image is not None
            else CubeEstimate(self.world.cube_position, True, 1.0)
        )
        joints = self.world.joint_state()
        observation = Observation(
            estimate,
            joints[:5],
            self.world.joint_velocity(),
            float(joints[5]),
            self.world.gripper_position,
            self.goal_xyz,
            self.steps / self.task.fps,
        )
        result = {"state": observation.as_vector()}
        if self.include_pixels:
            result["pixels"] = image if image is not None else self.world.render()
        return result, observation

    def compute_reward(self, achieved_goal: NDArray, desired_goal: NDArray) -> float | NDArray:
        """Sparse reward shared by online experience and hindsight relabeling."""
        distance = np.linalg.norm(np.asarray(achieved_goal) - np.asarray(desired_goal), axis=-1)
        reward = np.where(distance <= self.task.success_radius_m, 0.0, -1.0)
        return float(reward) if reward.ndim == 0 else reward.astype(np.float32)

    def _info(self, observation: Observation) -> dict[str, Any]:
        cube = self.world.cube_position
        error = float(np.linalg.norm(cube - self.goal_xyz))
        info: dict[str, Any] = {
            "is_success": error <= self.task.success_radius_m,
            "goal_distance_m": error,
            "cube_position_true_m": cube,
            "cube_position_estimated_m": observation.cube.position_m,
            "cube_detected": observation.cube.detected,
            "goal_xyz_m": self.goal_xyz.copy(),
            "reset_stage": self.reset_stage,
            "max_cube_height_m": self.max_cube_height_m,
            "cube_gripper_contact": self.world.cube_gripper_contact,
            "elapsed_s": self.steps / self.task.fps,
        }
        if self.last_command is not None:
            info.update(
                {
                    "requested_action": self.last_requested_action.as_vector(),
                    "measured_joint_deg": self.last_measured_joint_deg,
                    "joint_target_deg": self.last_command.joint_target_deg,
                    "gripper_target": self.last_command.gripper_target,
                    "actuator_target_rad": self.world.data.ctrl[self.world.actuators].copy(),
                    "actuator_force_nm": self.world.data.actuator_force[
                        self.world.actuators
                    ].copy(),
                    "executed_cartesian_delta_m": (
                        self.world.gripper_position - self.last_gripper_position_m
                    ).astype(np.float32),
                }
            )
            if isinstance(self.last_command, JointCommand):
                info.update(
                    ik_joint_action=self.last_ik_action.as_vector(),
                    ik_position_error_m=self.last_ik_position_error_m,
                    ik_joint_scale=self.last_ik_joint_scale,
                    safety_intervened=self.last_command.limited,
                    joint_limited=self.last_command.joint_limited,
                    fk_limited=self.last_command.fk_limited,
                    safety_scale=self.last_command.safety_scale,
                )
        return info

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, NDArray], dict[str, Any]]:
        super().reset(seed=seed)
        cube, self.goal_xyz, joints, settle_steps, self.reset_stage = self._reset_spec(
            options or {}
        )
        self.world.reset(cube, self.goal_xyz, joints, settle_steps)
        if self.controller is not None:
            self.controller.reset()
        if self.joint_controller is not None:
            self.joint_controller.reset(self.world.joint_state()[:5])
        self.steps = 0
        self.max_cube_height_m = float(self.world.cube_position[2])
        self.last_command = None
        self.last_requested_action = None
        self.last_ik_action = None
        self.last_measured_joint_deg = joints[:5].copy()
        observation_dict, observation = self._observation()
        return observation_dict, self._info(observation)

    def step(self, action: NDArray) -> tuple[dict[str, NDArray], float, bool, bool, dict[str, Any]]:
        parsed = (
            CartesianAction.from_array(action)
            if self.action_mode == "cartesian"
            else JointAction.from_array(action)
        )
        measured = self.world.joint_state()
        self.last_measured_joint_deg = measured[:5].copy()
        self.last_gripper_position_m = self.world.gripper_position
        self.last_requested_action = parsed
        if self.controller is not None:
            result = self.controller.command(measured, parsed)
            self.last_ik_action = result.ik_action
            self.last_command = result.command
            self.last_ik_position_error_m = result.ik_position_error_m
            self.last_ik_joint_scale = result.ik_joint_scale
        elif self.joint_controller is not None:
            self.last_command = self.joint_controller.propose(parsed)
        else:
            self.last_command = direct_joint_target(measured[:5], parsed, self.control_config)
        self.world.apply(self.last_command)
        if self.joint_controller is not None:
            self.joint_controller.commit(self.last_command.joint_target_deg)
        self.steps += 1

        self.max_cube_height_m = max(self.max_cube_height_m, float(self.world.cube_position[2]))
        terminated = False
        truncated = self.steps >= round(self.task.episode_seconds * self.task.fps)
        observation_dict, observation = self._observation()
        reward = self.compute_reward(self.world.cube_position, self.goal_xyz)
        return observation_dict, reward, terminated, truncated, self._info(observation)

    def render(self) -> NDArray:
        return self.world.render()

    def close(self) -> None:
        self.world.close()
