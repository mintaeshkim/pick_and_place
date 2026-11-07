"""Single-cube vision-based SO-101 pick-and-place environment."""

from collections import deque
from pathlib import Path
from typing import Any, ClassVar, Literal

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from so101_pick_place.config import ControlConfig, CurriculumConfig, TaskConfig, VisionConfig
from so101_pick_place.contracts import ARM_JOINTS, CubeEstimate, JointAction, Observation
from so101_pick_place.control import JointCommand, SafeJointController
from so101_pick_place.kinematics import MujocoPathChecker
from so101_pick_place.vision import CameraCalibration, ColorCubeEstimator

ASSETS = Path(__file__).parent / "assets"
HOME = np.array([0.0, -60.0, 60.0, 35.0, 0.0, 30.0], dtype=np.float64)
ALL_JOINTS = (*ARM_JOINTS, "gripper")
CURRICULUM_STAGES = ("place", "grasp", "full")
CurriculumStage = Literal["place", "grasp", "full"]
ObservationSource = Literal["vision", "oracle"]


def build_model() -> mujoco.MjModel:
    scene = mujoco.MjSpec.from_file(str(ASSETS / "scene.xml"))
    arm = mujoco.MjSpec.from_file(str(ASSETS / "robotstudio_so101" / "so101.xml"))
    scene.attach(arm, site="so101_mount", prefix="")
    return scene.compile()


class _World:
    def __init__(
        self, control: ControlConfig, height: int, width: int, render_enabled: bool = True
    ):
        self.model = build_model()
        self.substeps = max(1, round(1 / (control.fps * self.model.opt.timestep)))
        self.model.opt.timestep = 1 / (control.fps * self.substeps)
        self.data = mujoco.MjData(self.model)
        self.renderer = (
            mujoco.Renderer(self.model, height=height, width=width) if render_enabled else None
        )
        self.height, self.width = height, width

        self.qadr = np.array([self.model.joint(name).qposadr[0] for name in ALL_JOINTS])
        self.actuators = np.array([self.model.actuator(name).id for name in ALL_JOINTS])
        self.ctrl_low, self.ctrl_high = self.model.actuator_ctrlrange[self.actuators].T.copy()
        self.cube_body = self.model.body("cube").id
        self.cube_geom = self.model.geom("cube_geom").id
        self.cube_qadr = self.model.joint("cube_free").qposadr[0]
        self.cube_dadr = self.model.joint("cube_free").dofadr[0]
        self.goal_site = self.model.site("goal").id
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
        goal_xy: NDArray,
        joint_state: NDArray = HOME,
        settle_steps: int = 0,
    ) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qadr] = self.to_mujoco(joint_state)
        self.data.ctrl[self.actuators] = self.data.qpos[self.qadr]
        self.data.qpos[self.cube_qadr : self.cube_qadr + 7] = [*cube_position, 1, 0, 0, 0]
        self.model.site_pos[self.goal_site, :2] = goal_xy
        mujoco.mj_forward(self.model, self.data)
        if settle_steps:
            mujoco.mj_step(self.model, self.data, nstep=self.substeps * settle_steps)
        initial_control = self.data.ctrl[self.actuators].copy()
        self.command_queues = [
            deque([float(value)] * delay)
            for value, delay in zip(initial_control, self.command_delay_steps, strict=True)
        ]

    def grasp_center(self, joint_state: NDArray) -> NDArray:
        self.data.qpos[self.qadr] = self.to_mujoco(joint_state)
        mujoco.mj_forward(self.model, self.data)
        return 0.5 * (self.data.geom_xpos[self.fixed_jaw] + self.data.geom_xpos[self.moving_jaw])

    def to_mujoco(self, joint_state: NDArray) -> NDArray:
        values = np.deg2rad(np.asarray(joint_state, dtype=np.float64))
        values[5] = self.ctrl_low[5] + joint_state[5] / 100.0 * (
            self.ctrl_high[5] - self.ctrl_low[5]
        )
        return np.clip(values, self.ctrl_low, self.ctrl_high)

    def joint_state(self) -> NDArray:
        values = np.rad2deg(self.data.qpos[self.qadr])
        values[5] = (
            (self.data.qpos[self.qadr[5]] - self.ctrl_low[5])
            / (self.ctrl_high[5] - self.ctrl_low[5])
            * 100.0
        )
        return values.astype(np.float32)

    def apply(self, command: JointCommand) -> None:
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
    """The policy sees RGB-derived cube position; simulator truth stays in reward and info."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        task: TaskConfig | None = None,
        control: ControlConfig | None = None,
        vision: VisionConfig | None = None,
        curriculum: CurriculumConfig | None = None,
        image_size: tuple[int, int] = (480, 640),
        observation_source: ObservationSource = "vision",
        include_pixels: bool = True,
    ):
        super().__init__()
        task = task or TaskConfig()
        control = control or ControlConfig()
        vision = vision or VisionConfig()
        curriculum = curriculum or CurriculumConfig()
        if task.fps != control.fps:
            raise ValueError("task and control fps must match")
        if observation_source not in ("vision", "oracle"):
            raise ValueError(f"unknown observation source: {observation_source}")
        self.task, self.control_config, self.curriculum = task, control, curriculum
        self.observation_source, self.include_pixels = observation_source, include_pixels
        self.set_curriculum(curriculum)
        self.world = _World(
            control,
            *image_size,
            render_enabled=observation_source == "vision" or include_pixels,
        )
        self.estimator = ColorCubeEstimator(vision)
        self.controller = SafeJointController(control, MujocoPathChecker(self.world.model, control))
        self.goal_xy = np.zeros(2)
        self.curriculum_stage: CurriculumStage = "full"
        self.steps = 0
        self.success_steps = 0
        self.has_lifted = False
        self.max_cube_height_m = 0.0
        self.last_command: JointCommand | None = None

        max_delta = np.asarray(control.max_velocity_deg_s) / control.fps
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

    def set_curriculum(self, curriculum: CurriculumConfig) -> None:
        """Apply a reset distribution without rebuilding MuJoCo or policy wrappers."""
        weights = np.asarray(curriculum.stage_weights, dtype=np.float64)
        if weights.shape != (3,) or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("curriculum stage weights must be three non-negative values")
        for distance in (
            curriculum.place_height_m,
            curriculum.place_goal_distance_m,
            curriculum.grasp_goal_distance_m,
            curriculum.full_goal_distance_m,
        ):
            if distance is not None and (distance[0] < 0 or distance[1] < distance[0]):
                raise ValueError("curriculum goal distances must be non-negative and ordered")
        if not 0.0 <= curriculum.full_start_blend <= 1.0:
            raise ValueError("full-start blend must be between zero and one")
        self.curriculum = curriculum
        self.stage_probabilities = weights / weights.sum()

    def _sample_task(self) -> tuple[NDArray, NDArray]:
        cube = self.np_random.uniform(self.task.cube_xy_low_m, self.task.cube_xy_high_m)
        return cube, self._sample_goal(cube)

    def _sample_goal(self, cube_xy: NDArray) -> NDArray:
        for _ in range(100):
            goal = self.np_random.uniform(self.task.goal_xy_low_m, self.task.goal_xy_high_m)
            if np.linalg.norm(goal - cube_xy) >= self.task.min_start_goal_distance_m:
                return goal
        raise RuntimeError("could not sample separated cube and goal positions")

    def _sample_arm_pose(self, stage: CurriculumStage) -> NDArray:
        pan_limit = 8.0 if stage == "place" else 25.0
        shoulder_pan = self.np_random.uniform(-pan_limit, pan_limit)
        shoulder_lift = self.np_random.uniform(-10.0, -3.0)
        elbow_flex = self.np_random.uniform(10.0, 30.0 if stage == "place" else 16.0)
        wrist_flex = 90.0 - shoulder_lift - elbow_flex
        gripper = (
            self.curriculum.grasped_gripper_opening
            if stage == "place"
            else self.curriculum.approach_gripper_opening
        )
        return np.array(
            [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, 0.0, gripper],
            dtype=np.float64,
        )

    def _sample_goal_at_distance(
        self, cube_xy: NDArray, distance_range: tuple[float, float] | None
    ) -> NDArray:
        if distance_range is None:
            return self._sample_goal(cube_xy)
        low, high = distance_range
        for _ in range(100):
            angle = self.np_random.uniform(-np.pi, np.pi)
            distance = self.np_random.uniform(low, high)
            goal = cube_xy + distance * np.array([np.cos(angle), np.sin(angle)])
            if np.all(goal >= self.task.goal_xy_low_m) and np.all(goal <= self.task.goal_xy_high_m):
                return goal
        raise RuntimeError("could not sample a curriculum goal")

    def _sample_curriculum_reset(
        self, stage: CurriculumStage
    ) -> tuple[NDArray, NDArray, NDArray, int]:
        if stage == "full" and self.curriculum.full_random_task:
            cube_xy, goal_xy = self._sample_task()
            return np.append(cube_xy, 0.015), goal_xy, HOME.copy(), 0

        for _ in range(100):
            joints = self._sample_arm_pose("place" if stage == "place" else "grasp")
            closed = joints.copy()
            closed[5] = self.curriculum.grasped_gripper_opening
            grasp_center = self.world.grasp_center(closed)
            height_range = (
                self.curriculum.place_height_m
                if stage == "place"
                else (self.task.lift_height_m + 0.01, float("inf"))
            )
            if (
                np.all(grasp_center[:2] >= self.task.cube_xy_low_m)
                and np.all(grasp_center[:2] <= self.task.cube_xy_high_m)
                and height_range[0] <= grasp_center[2] <= height_range[1]
            ):
                break
        else:
            raise RuntimeError("could not sample a valid curriculum arm pose")

        if stage == "place":
            goal_xy = self._sample_goal_at_distance(
                grasp_center[:2], self.curriculum.place_goal_distance_m
            )
            return grasp_center, goal_xy, joints, 5
        distance_range = (
            self.curriculum.grasp_goal_distance_m
            if stage == "grasp"
            else self.curriculum.full_goal_distance_m
        )
        goal_xy = self._sample_goal_at_distance(grasp_center[:2], distance_range)
        if stage == "full":
            blend = self.curriculum.full_start_blend
            joints = (1.0 - blend) * joints + blend * HOME
        return np.append(grasp_center[:2], 0.015), goal_xy, joints, 0

    def _reset_spec(
        self, options: dict[str, Any]
    ) -> tuple[NDArray, NDArray, NDArray, int, CurriculumStage]:
        requested = options.get("stage")
        stage = (
            str(requested)
            if requested is not None
            else str(self.np_random.choice(CURRICULUM_STAGES, p=self.stage_probabilities))
        )
        if stage not in CURRICULUM_STAGES:
            raise ValueError(f"unknown curriculum stage: {stage}")
        if "cube_xy_m" in options or "goal_xy_m" in options:
            if stage != "full" or "cube_xy_m" not in options or "goal_xy_m" not in options:
                raise ValueError("fixed cube and goal coordinates require a full-stage reset")
            cube = np.asarray(options["cube_xy_m"], dtype=np.float64)
            goal = np.asarray(options["goal_xy_m"], dtype=np.float64)
            if cube.shape != (2,) or goal.shape != (2,):
                raise ValueError("fixed cube and goal coordinates must have shape (2,)")
            if not (
                np.all(cube >= self.task.cube_xy_low_m)
                and np.all(cube <= self.task.cube_xy_high_m)
                and np.all(goal >= self.task.goal_xy_low_m)
                and np.all(goal <= self.task.goal_xy_high_m)
            ):
                raise ValueError("fixed cube or goal is outside the task workspace")
            if np.linalg.norm(goal - cube) < self.task.min_start_goal_distance_m:
                raise ValueError("fixed cube and goal are too close")
            return np.append(cube, 0.015), goal, HOME.copy(), 0, "full"

        cube, goal, joints, settle_steps = self._sample_curriculum_reset(stage)
        return cube, goal, joints, settle_steps, stage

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
            float(joints[5]),
            self.goal_xy,
            self.steps / self.task.fps,
        )
        result = {"state": observation.as_vector()}
        if self.include_pixels:
            result["pixels"] = image if image is not None else self.world.render()
        return result, observation

    def _is_placed(self) -> bool:
        cube = self.world.cube_position
        return bool(
            self.has_lifted
            and np.linalg.norm(cube[:2] - self.goal_xy) <= self.task.success_radius_m
            and cube[2] <= 0.022
            and self.world.cube_speed <= self.task.settled_speed_m_s
            and self.world.joint_state()[5] >= self.task.released_gripper_opening
        )

    def _info(self, observation: Observation) -> dict[str, Any]:
        cube = self.world.cube_position
        error = float(np.linalg.norm(cube[:2] - self.goal_xy))
        info: dict[str, Any] = {
            "is_success": self.success_steps
            >= round(self.task.success_hold_seconds * self.task.fps),
            "placement_error_m": error,
            "cube_position_true_m": cube,
            "cube_position_estimated_m": observation.cube.position_m,
            "cube_detected": observation.cube.detected,
            "goal_xy_m": self.goal_xy.copy(),
            "curriculum_stage": self.curriculum_stage,
            "has_lifted": self.has_lifted,
            "max_cube_height_m": self.max_cube_height_m,
            "cube_gripper_contact": self.world.cube_gripper_contact,
            "is_placed": self._is_placed(),
            "elapsed_s": self.steps / self.task.fps,
        }
        if self.last_command is not None:
            info.update(
                {
                    "joint_target_deg": self.last_command.joint_target_deg,
                    "safety_intervened": self.last_command.limited,
                    "safety_scale": self.last_command.safety_scale,
                    "safety_reason": self.last_command.safety.reason,
                    "minimum_table_clearance_m": self.last_command.safety.minimum_clearance_m,
                }
            )
        return info

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, NDArray], dict[str, Any]]:
        super().reset(seed=seed)
        cube, self.goal_xy, joints, settle_steps, self.curriculum_stage = self._reset_spec(
            options or {}
        )
        self.world.reset(cube, self.goal_xy, joints, settle_steps)
        self.controller.reset()
        self.steps = self.success_steps = 0
        self.max_cube_height_m = float(self.world.cube_position[2])
        self.has_lifted = (
            self.max_cube_height_m >= self.task.lift_height_m and self.world.cube_gripper_contact
        )
        self.last_command = None
        observation_dict, observation = self._observation()
        return observation_dict, self._info(observation)

    def step(self, action: NDArray) -> tuple[dict[str, NDArray], float, bool, bool, dict[str, Any]]:
        parsed = JointAction.from_array(action)
        measured = self.world.joint_state()
        self.last_command = self.controller.command(measured[:5], float(measured[5]), parsed)
        self.world.apply(self.last_command)
        self.steps += 1

        self.max_cube_height_m = max(self.max_cube_height_m, float(self.world.cube_position[2]))
        self.has_lifted = self.has_lifted or (
            self.world.cube_position[2] >= self.task.lift_height_m
            and self.world.cube_gripper_contact
        )
        placed = self._is_placed()
        self.success_steps = self.success_steps + 1 if placed else 0
        terminated = self.success_steps >= round(self.task.success_hold_seconds * self.task.fps)
        truncated = not terminated and self.steps >= round(
            self.task.episode_seconds * self.task.fps
        )
        observation_dict, observation = self._observation()
        return observation_dict, float(terminated), terminated, truncated, self._info(observation)

    def render(self) -> NDArray:
        return self.world.render()

    def close(self) -> None:
        self.world.close()
