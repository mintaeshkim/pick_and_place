"""Native MuJoCo position actuators and the command delay queues."""

from collections import deque
from pathlib import Path

import mujoco
import numpy as np
from numpy.typing import NDArray

from envs.so101.config import ControlConfig
from envs.so101.contracts import ALL_JOINTS
from envs.so101.control import JointTarget
from envs.so101.vision import CameraCalibration

ASSETS = Path(__file__).parent / "assets"
HOME = np.array([0.0, -43.0, 38.0, 55.0, 0.0, 30.0], dtype=np.float64)
FRAME_OUTER_HALF_M = 0.111 / 2
FRAME_WALL_M = 0.016
FRAME_INNER_HALF_M = FRAME_OUTER_HALF_M - FRAME_WALL_M
FRAME_HEIGHT_M = 0.019


def build_model(with_frame: bool = False) -> mujoco.MjModel:
    scene = mujoco.MjSpec.from_file(str(ASSETS / "scene.xml"))
    if with_frame:
        scene.site("goal").rgba[3] = 0
        frame = scene.worldbody.add_body(name="goal_frame")
        offset = FRAME_OUTER_HALF_M - FRAME_WALL_M / 2
        z = FRAME_HEIGHT_M / 2
        for side in (-1, 1):
            for axis in (0, 1):
                pos = [0.0, 0.0, z]
                pos[axis] = side * offset
                size = [FRAME_INNER_HALF_M if axis else FRAME_OUTER_HALF_M] * 2 + [z]
                size[axis] = FRAME_WALL_M / 2
                frame.add_geom(
                    name=f"frame_wall_{axis}_{side}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=pos,
                    size=size,
                    rgba=[0.08, 0.75, 0.18, 1.0],
                )
    arm = mujoco.MjSpec.from_file(str(ASSETS / "robotstudio_so101" / "so101.xml"))
    scene.attach(arm, site="so101_mount", prefix="")
    return scene.compile()


class World:
    def __init__(
        self,
        control: ControlConfig,
        height: int,
        width: int,
        render_enabled: bool = True,
        with_frame: bool = False,
    ):
        self.model = build_model(with_frame)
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
        self.table_geom = self.model.geom("table").id
        self.frame_body = self.model.body("goal_frame").id if with_frame else None
        self.cube_qadr = self.model.joint("cube_free").qposadr[0]
        self.cube_dadr = self.model.joint("cube_free").dofadr[0]
        self.goal_site = self.model.site("goal").id
        self.gripper_site = self.model.site("gripperframe").id
        self.camera = self.model.camera("scene_camera").id
        gripper_body = self.model.body("gripper").id
        moving_jaw_body = self.model.body("moving_jaw_so101_v1").id
        self.fixed_jaw_geoms = set(np.flatnonzero(self.model.geom_bodyid == gripper_body))
        self.moving_jaw_geoms = set(np.flatnonzero(self.model.geom_bodyid == moving_jaw_body))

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
    ) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qadr] = self.to_mujoco(joint_state)
        self.data.ctrl[self.actuators] = self.data.qpos[self.qadr]
        self.data.qpos[self.cube_qadr : self.cube_qadr + 7] = [*cube_position, 1, 0, 0, 0]
        self.model.site_pos[self.goal_site] = goal_xyz
        if self.frame_body is not None:
            self.model.body_pos[self.frame_body, :2] = goal_xyz[:2]
        mujoco.mj_forward(self.model, self.data)
        initial_goal = self.data.qpos[self.qadr].copy()
        self.data.ctrl[self.actuators] = initial_goal
        self.command_queues = [
            deque([float(value)] * delay)
            for value, delay in zip(initial_goal, self.command_delay_steps, strict=True)
        ]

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

    def apply(self, command: JointTarget) -> None:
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
    def cube_half_extents(self) -> NDArray:
        rotation = self.data.geom_xmat[self.cube_geom].reshape(3, 3)
        return np.abs(rotation) @ self.model.geom_size[self.cube_geom]

    @property
    def cube_contacts(self) -> set[int]:
        geoms = set()
        for contact in self.data.contact[: self.data.ncon]:
            if contact.geom1 == self.cube_geom:
                geoms.add(contact.geom2)
            elif contact.geom2 == self.cube_geom:
                geoms.add(contact.geom1)
        return geoms

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
