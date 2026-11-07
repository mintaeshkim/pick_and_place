"""Single-cube vision-based SO-101 pick-and-place environment."""

from collections import deque
from pathlib import Path
from typing import Any, ClassVar

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from so101_pick_place.config import ControlConfig, TaskConfig, VisionConfig
from so101_pick_place.contracts import ARM_JOINTS, JointAction, Observation
from so101_pick_place.control import JointCommand, SafeJointController
from so101_pick_place.kinematics import MujocoPathChecker
from so101_pick_place.vision import CameraCalibration, ColorCubeEstimator

ASSETS = Path(__file__).parent / "assets"
HOME = np.array([0.0, -60.0, 60.0, 35.0, 0.0, 30.0], dtype=np.float64)
ALL_JOINTS = (*ARM_JOINTS, "gripper")


def build_model() -> mujoco.MjModel:
    scene = mujoco.MjSpec.from_file(str(ASSETS / "scene.xml"))
    arm = mujoco.MjSpec.from_file(str(ASSETS / "robotstudio_so101" / "so101.xml"))
    scene.attach(arm, site="so101_mount", prefix="")
    return scene.compile()


class _World:
    def __init__(self, control: ControlConfig, height: int, width: int):
        self.model = build_model()
        self.substeps = max(1, round(1 / (control.fps * self.model.opt.timestep)))
        self.model.opt.timestep = 1 / (control.fps * self.substeps)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=height, width=width)
        self.height, self.width = height, width

        self.qadr = np.array([self.model.joint(name).qposadr[0] for name in ALL_JOINTS])
        self.actuators = np.array([self.model.actuator(name).id for name in ALL_JOINTS])
        self.ctrl_low, self.ctrl_high = self.model.actuator_ctrlrange[self.actuators].T.copy()
        self.cube_body = self.model.body("cube").id
        self.cube_qadr = self.model.joint("cube_free").qposadr[0]
        self.cube_dadr = self.model.joint("cube_free").dofadr[0]
        self.goal_site = self.model.site("goal").id
        self.camera = self.model.camera("scene_camera").id
        latencies = (*control.joint_command_latency_s, control.gripper_command_latency_s)
        self.command_delay_steps = [int(np.ceil(delay * control.fps)) for delay in latencies]
        self.command_queues: list[deque[float]] = []

    def reset(self, cube_xy: NDArray, goal_xy: NDArray) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qadr] = self.to_mujoco(HOME)
        self.data.ctrl[self.actuators] = self.data.qpos[self.qadr]
        initial_control = self.data.ctrl[self.actuators].copy()
        self.command_queues = [
            deque([float(value)] * delay)
            for value, delay in zip(initial_control, self.command_delay_steps, strict=True)
        ]
        self.data.qpos[self.cube_qadr : self.cube_qadr + 7] = [*cube_xy, 0.015, 1, 0, 0, 0]
        self.model.site_pos[self.goal_site, :2] = goal_xy
        mujoco.mj_forward(self.model, self.data)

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

    def close(self) -> None:
        self.renderer.close()


class PickAndPlaceEnv(gym.Env):
    """The policy sees RGB-derived cube position; simulator truth stays in reward and info."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        task: TaskConfig | None = None,
        control: ControlConfig | None = None,
        vision: VisionConfig | None = None,
        image_size: tuple[int, int] = (480, 640),
    ):
        super().__init__()
        task = task or TaskConfig()
        control = control or ControlConfig()
        vision = vision or VisionConfig()
        if task.fps != control.fps:
            raise ValueError("task and control fps must match")
        self.task, self.control_config = task, control
        self.world = _World(control, *image_size)
        self.estimator = ColorCubeEstimator(vision)
        self.controller = SafeJointController(control, MujocoPathChecker(self.world.model, control))
        self.goal_xy = np.zeros(2)
        self.steps = 0
        self.success_steps = 0
        self.last_command: JointCommand | None = None

        max_delta = np.asarray(control.max_velocity_deg_s) / control.fps
        self.action_space = spaces.Box(
            np.append(-max_delta, control.gripper_min).astype(np.float32),
            np.append(max_delta, control.gripper_max).astype(np.float32),
        )
        image = spaces.Box(0, 255, (*image_size, 3), dtype=np.uint8)
        self.observation_space = spaces.Dict(
            {
                "state": spaces.Box(-np.inf, np.inf, (Observation.SIZE,), dtype=np.float32),
                "pixels": image,
            }
        )

    def _sample_task(self) -> tuple[NDArray, NDArray]:
        cube = self.np_random.uniform(self.task.cube_xy_low_m, self.task.cube_xy_high_m)
        for _ in range(100):
            goal = self.np_random.uniform(self.task.goal_xy_low_m, self.task.goal_xy_high_m)
            if np.linalg.norm(goal - cube) >= self.task.min_start_goal_distance_m:
                return cube, goal
        raise RuntimeError("could not sample separated cube and goal positions")

    def _observation(self) -> tuple[dict[str, NDArray], Observation]:
        image = self.world.render()
        estimate = self.estimator.estimate(image, self.world.camera_calibration())
        joints = self.world.joint_state()
        observation = Observation(
            estimate,
            joints[:5],
            float(joints[5]),
            self.goal_xy,
            self.steps / self.task.fps,
        )
        return {"state": observation.as_vector(), "pixels": image}, observation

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

    def reset(self, seed: int | None = None, **_: Any) -> tuple[dict[str, NDArray], dict[str, Any]]:
        super().reset(seed=seed)
        cube_xy, self.goal_xy = self._sample_task()
        self.world.reset(cube_xy, self.goal_xy)
        self.controller.reset()
        self.steps = self.success_steps = 0
        self.last_command = None
        observation_dict, observation = self._observation()
        return observation_dict, self._info(observation)

    def step(self, action: NDArray) -> tuple[dict[str, NDArray], float, bool, bool, dict[str, Any]]:
        parsed = JointAction.from_array(action)
        measured = self.world.joint_state()
        self.last_command = self.controller.command(measured[:5], float(measured[5]), parsed)
        self.world.apply(self.last_command)
        self.steps += 1

        cube = self.world.cube_position
        placed = (
            np.linalg.norm(cube[:2] - self.goal_xy) <= self.task.success_radius_m
            and cube[2] <= 0.022
            and self.world.cube_speed <= self.task.settled_speed_m_s
            and self.world.joint_state()[5] >= self.task.released_gripper_opening
        )
        self.success_steps = self.success_steps + 1 if placed else 0
        terminated = self.success_steps >= round(self.task.success_hold_seconds * self.task.fps)
        truncated = self.steps >= round(self.task.episode_seconds * self.task.fps)
        observation_dict, observation = self._observation()
        return observation_dict, float(terminated), terminated, truncated, self._info(observation)

    def render(self) -> NDArray:
        return self.world.render()

    def close(self) -> None:
        self.world.close()
