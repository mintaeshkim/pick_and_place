"""Build, step and render the shared SO-101 tabletop scene."""

from collections import deque
from collections.abc import Mapping
from pathlib import Path

import mujoco
import numpy as np
from numpy.typing import NDArray

from config import LEGACY_XML, SYSID_XML, ControlConfig
from robot.control import ALL_JOINTS, HOME_POSE, JointTarget

ASSETS = Path(__file__).parent / "assets"
SCENE_APPEARANCE = "white-lego-v3"
RENDER_SIZES = {"wrist": (360, 640), "external": (480, 640)}
CAMERA_NAMES = {"wrist": "wrist_cam", "external": "scene_camera"}
DECOR = {"contype": 0, "conaffinity": 0, "group": 2, "mass": 0}
HOME = np.array(HOME_POSE, dtype=np.float64)
FRAME_OUTER_HALF_M = 0.111 / 2
FRAME_WALL_M = 0.016
FRAME_INNER_HALF_M = FRAME_OUTER_HALF_M - FRAME_WALL_M
FRAME_HEIGHT_M = 0.019
FRAME_MASS_KG = 0.055


def build_model(assets_dir: Path = ASSETS, robot_xml: str = LEGACY_XML) -> mujoco.MjModel:
    if robot_xml not in (LEGACY_XML, SYSID_XML):
        raise ValueError(f"unknown SO-101 robot XML: {robot_xml}")
    scene = mujoco.MjSpec.from_file(str(assets_dir / "scene.xml"))
    add_cube_details(scene.body("cube"))
    scene.site("goal").rgba[3] = 0
    frame = scene.worldbody.add_body(name="goal_frame")
    appearance = (
        {"material": "goal_frame"}
        if scene.material("goal_frame") is not None
        else {"rgba": [0.08, 0.75, 0.18, 1.0]}
    )
    volume_m3 = 4 * (FRAME_OUTER_HALF_M**2 - FRAME_INNER_HALF_M**2) * FRAME_HEIGHT_M
    density = FRAME_MASS_KG / volume_m3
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
                density=density,
                **appearance,
            )
    add_frame_details(frame, FRAME_OUTER_HALF_M, FRAME_HEIGHT_M)
    arm = mujoco.MjSpec.from_file(str(assets_dir / "robotstudio_so101" / robot_xml))
    scene.attach(arm, site="so101_mount", prefix="")
    return scene.compile()


def add_cube_details(cube: mujoco.MjsBody) -> None:
    half = cube.geoms[0].size[0]
    for i in range(4):
        for j in range(4):
            cube.add_geom(
                name=f"decor_cube_stud_{i}_{j}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[(i - 1.5) * half / 2, (j - 1.5) * half / 2, half + 0.0008],
                size=[0.00235, 0.0008, 0],
                material="cube",
                **DECOR,
            )


def add_frame_details(frame: mujoco.MjsBody, outer_half: float, height: float) -> None:
    pitch = 2 * outer_half / 14
    for i in range(14):
        for j in range(14):
            if 2 <= i < 12 and 2 <= j < 12:
                continue
            frame.add_geom(
                name=f"decor_frame_stud_{i}_{j}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[(i - 6.5) * pitch, (j - 6.5) * pitch, height + 0.0008],
                size=[0.00235, 0.0008, 0],
                material="goal_frame",
                **DECOR,
            )


def saved_camera_geometry(geometry: dict) -> dict:
    # Checkpoints made before recording the external lens height used 40.5 cm.
    return {**geometry, "external": {"height_m": 0.405, **geometry["external"]}}


class World:
    def __init__(
        self,
        control: ControlConfig,
        height: int,
        width: int,
        render_enabled: bool = True,
        assets_dir: Path = ASSETS,
        robot_xml: str = LEGACY_XML,
    ):
        self.model = build_model(assets_dir, robot_xml)
        self.substeps = max(1, round(1 / (control.fps * self.model.opt.timestep)))
        self.model.opt.timestep = 1 / (control.fps * self.substeps)
        self.data = mujoco.MjData(self.model)
        self.renderer = self._make_renderer(height, width) if render_enabled else None
        self._renderers = {} if self.renderer is None else {(height, width): self.renderer}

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
        self.frame_body = self.model.body("goal_frame").id
        self.cube_qadr = self.model.joint("cube_free").qposadr[0]
        self.cube_dadr = self.model.joint("cube_free").dofadr[0]
        self.goal_site = self.model.site("goal").id
        self.gripper_site = self.model.site("gripperframe").id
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
        *,
        cube_yaw_deg: float = 0.0,
        frame_yaw_deg: float = 0.0,
    ) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qadr] = self.to_mujoco(joint_state)
        self.data.ctrl[self.actuators] = self.data.qpos[self.qadr]
        cube_half_yaw, frame_half_yaw = np.deg2rad([cube_yaw_deg, frame_yaw_deg]) / 2
        self.data.qpos[self.cube_qadr : self.cube_qadr + 7] = [
            *cube_position,
            np.cos(cube_half_yaw),
            0,
            0,
            np.sin(cube_half_yaw),
        ]
        self.model.site_pos[self.goal_site] = goal_xyz
        self.model.body_pos[self.frame_body, :2] = goal_xyz[:2]
        self.model.body_quat[self.frame_body] = [
            np.cos(frame_half_yaw),
            0,
            0,
            np.sin(frame_half_yaw),
        ]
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

    def _make_renderer(self, height: int, width: int):
        renderer = mujoco.Renderer(self.model, height=height, width=width)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
        return renderer

    def render_config(self) -> dict:
        return {
            "msaa_samples": int(self.model.vis.quality.offsamples),
            "shadows": bool(self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]),
            "appearance": SCENE_APPEARANCE,
        }

    def render_views(
        self, image_sizes: Mapping[str, tuple[int, int]] | None = None
    ) -> dict[str, NDArray]:
        return {
            view: self.render(camera, None if image_sizes is None else image_sizes[view])
            for view, camera in CAMERA_NAMES.items()
        }

    def render(
        self,
        camera: str = "scene_camera",
        image_size: tuple[int, int] | None = None,
        *,
        depth=False,
    ) -> NDArray:
        if self.renderer is None:
            raise RuntimeError("rendering is disabled for this environment")
        renderer = self.renderer
        if image_size is not None:
            if image_size not in self._renderers:
                height, width = image_size
                self._renderers[image_size] = self._make_renderer(height, width)
            renderer = self._renderers[image_size]
        renderer.update_scene(self.data, camera=camera)
        if depth:
            renderer.enable_depth_rendering()
            try:
                return renderer.render()
            finally:
                renderer.disable_depth_rendering()
        return renderer.render().copy()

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
    def cube_inside_frame(self) -> bool:
        frame_axes = self.data.xmat[self.frame_body].reshape(3, 3).T[:2]
        cube_axes = self.data.geom_xmat[self.cube_geom].reshape(3, 3)
        offset = self.data.geom_xpos[self.cube_geom] - self.data.xpos[self.frame_body]
        half_extents = np.abs(frame_axes @ cube_axes) @ self.model.geom_size[self.cube_geom]
        return bool(np.all(np.abs(frame_axes @ offset) + half_extents <= FRAME_INNER_HALF_M))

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
        for renderer in self._renderers.values():
            renderer.close()
