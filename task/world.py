"""Build, step and render the shared SO-101 tabletop scene."""

import hashlib
from collections import deque
from collections.abc import Mapping
from pathlib import Path

import cv2
import mujoco
import numpy as np
from numpy.typing import NDArray

from config import FIXED_FRAME_GOAL_M, LEGACY_XML, SYSID_XML, ControlConfig
from robot.control import ALL_JOINTS, HOME_POSE, JointTarget

ASSETS = Path(__file__).parent / "assets"
ORIGINAL_APPEARANCE = "white-lego-v3"  # Published policies use the unmodified XML appearance.
SCENE_APPEARANCE = "white-lego-v5"
RENDER_SIZES = {"wrist": (360, 640), "external": (480, 640)}
CAMERA_NAMES = {"wrist": "wrist_cam", "external": "scene_camera"}
DECOR = {"contype": 0, "conaffinity": 0, "group": 2, "mass": 0}
HOME = np.array(HOME_POSE, dtype=np.float64)
FRAME_OUTER_HALF_M = 0.111 / 2
FRAME_WALL_M = 0.016
FRAME_INNER_HALF_M = FRAME_OUTER_HALF_M - FRAME_WALL_M
FRAME_HEIGHT_M = 0.019
FRAME_MASS_KG = 0.055


def xml_signature(robot_xml=LEGACY_XML):
    """Unloaded SysID captures used the 250/5 reference unless another robot is specified."""
    if robot_xml not in (LEGACY_XML, SYSID_XML):
        raise ValueError("unknown SysID robot XML")
    return {
        p: hashlib.sha256((ASSETS / p).read_bytes()).hexdigest()
        for p in ("scene.xml", f"robotstudio_so101/{robot_xml}")
    }


def advance_gripper(previous, goal, increments):
    """One physics tick of the internal servo reference; do not clamp measured q or qdot."""
    opening, closing = increments
    return previous + np.clip(goal - previous, -closing, opening)


def build_model(
    assets_dir: Path = ASSETS,
    robot_xml: str = SYSID_XML,
    *,
    appearance: str = SCENE_APPEARANCE,
) -> mujoco.MjModel:
    if robot_xml not in (LEGACY_XML, SYSID_XML):
        raise ValueError(f"unknown SO-101 robot XML: {robot_xml}")
    scene = mujoco.MjSpec.from_file(str(assets_dir / "scene.xml"))
    add_cube_details(scene.body("cube"))
    scene.site("goal").pos = FIXED_FRAME_GOAL_M
    scene.site("goal").rgba[3] = 0
    frame = scene.worldbody.add_body(name="goal_frame", pos=[*FIXED_FRAME_GOAL_M[:2], 0.0])
    frame_material = (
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
                **frame_material,
            )
    add_frame_details(frame, FRAME_OUTER_HALF_M, FRAME_HEIGHT_M)
    arm = mujoco.MjSpec.from_file(str(assets_dir / "robotstudio_so101" / robot_xml))
    if appearance != ORIGINAL_APPEARANCE:
        # Keep the hashed robot XMLs intact for existing demos, SysID and checkpoints.
        profiles = mujoco.MjSpec.from_file(str(assets_dir / "wrist_camera.xml"))
        profile = profiles.camera(appearance)
        if profile is None:
            raise ValueError(f"unsupported scene appearance: {appearance}")
        wrist = arm.camera("wrist_cam")
        wrist.pos, wrist.quat, wrist.fovy = profile.pos, profile.quat, profile.fovy
        for material in ("cube", "goal_frame"):
            scene.material(material).rgba[:3] *= 0.76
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
        robot_xml: str = SYSID_XML,
        *,
        appearance: str = SCENE_APPEARANCE,
    ):
        self.appearance = appearance
        self.robot_xml_path = assets_dir / "robotstudio_so101" / robot_xml
        self.model = build_model(assets_dir, robot_xml, appearance=appearance)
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
        self.nominal_table_center_z = float(self.model.geom_pos[self.table_geom, 2])
        self.frame_body = self.model.body("goal_frame").id
        self.cube_qadr = self.model.joint("cube_free").qposadr[0]
        self.cube_dadr = self.model.joint("cube_free").dofadr[0]
        self.goal_site = self.model.site("goal").id
        self.gripper_site = self.model.site("gripperframe").id
        gripper_body = self.model.body("gripper").id
        self.gripper_body = gripper_body
        self.jaw_tips = [self.model.geom(f"{jaw}_jaw_sph_tip1").id for jaw in ("fixed", "moving")]
        moving_jaw_body = self.model.body("moving_jaw_so101_v1").id
        self.fixed_jaw_geoms = set(np.flatnonzero(self.model.geom_bodyid == gripper_body))
        self.moving_jaw_geoms = set(np.flatnonzero(self.model.geom_bodyid == moving_jaw_body))
        # Only physical finger proxies and finger collision meshes qualify as a pinch.
        # The fixed jaw body also carries a motor housing; camera/palm contact is not a grasp.
        self.finger_geoms = tuple(
            {
                g
                for g in geoms
                if self.model.geom(g).name.startswith(prefix) or self.model.geom_group[g] == 4
            }
            for prefix, geoms in (
                ("fixed_jaw_", self.fixed_jaw_geoms),
                ("moving_jaw_", self.moving_jaw_geoms),
            )
        )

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
        self.gripper_step_limits = None  # Opt-in, simulation-only A/B; original plant is unchanged.

    def reset(
        self,
        cube_position: NDArray,
        goal_xyz: NDArray,
        joint_state: NDArray = HOME,
        *,
        cube_yaw_deg: float = 0.0,
        frame_yaw_deg: float = 0.0,
        table_offset_m: float = 0.0,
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
        # Move the actual support and rim, never the robot mount or the camera extrinsics.
        self.model.geom_pos[self.table_geom, 2] = self.nominal_table_center_z + table_offset_m
        self.model.body_pos[self.frame_body] = [*goal_xyz[:2], table_offset_m]
        self.model.body_quat[self.frame_body] = [
            np.cos(frame_half_yaw),
            0,
            0,
            np.sin(frame_half_yaw),
        ]
        mujoco.mj_forward(self.model, self.data)
        self.table_z = float(
            self.data.geom_xpos[self.table_geom, 2] + self.model.geom_size[self.table_geom, 2]
        )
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

    def gripper_increments(self, opening_closing_rates):
        rates = np.asarray(opening_closing_rates, dtype=float)
        if rates.shape != (2,) or not np.isfinite(rates).all() or np.any(rates <= 0):
            raise ValueError("expected positive finite opening and closing rates in units/s")
        return (
            rates * (self.position_high[5] - self.position_low[5]) / 100 * self.model.opt.timestep
        )

    def apply(self, command: JointTarget, *, nstep=None, after_tick=None) -> None:
        nstep = self.substeps if nstep is None else nstep
        target = np.append(command.joint_target_deg, command.gripper_target)
        desired = self.to_mujoco(target)
        delayed = np.empty(6)
        for index, (queue, value) in enumerate(zip(self.command_queues, desired, strict=True)):
            queue.append(float(value))
            delayed[index] = queue.popleft()
        if self.gripper_step_limits is None:
            self.data.ctrl[self.actuators] = delayed
            if after_tick is None:
                mujoco.mj_step(self.model, self.data, nstep=nstep)
                return
        else:
            # Same delay queue and PD actuator. Only the internal gripper setpoint slews.
            self.data.ctrl[self.actuators[:5]] = delayed[:5]
            grip = self.actuators[5]
        for _ in range(nstep):
            if self.gripper_step_limits is not None:
                self.data.ctrl[grip] = advance_gripper(
                    self.data.ctrl[grip], delayed[5], self.gripper_step_limits
                )
            mujoco.mj_step(self.model, self.data)
            if after_tick is not None and after_tick():
                break

    def _make_renderer(self, height: int, width: int):
        renderer = mujoco.Renderer(self.model, height=height, width=width)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
        return renderer

    def render_config(self) -> dict:
        return {
            "msaa_samples": int(self.model.vis.quality.offsamples),
            "shadows": bool(self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]),
            "appearance": self.appearance,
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

    def external_goal_mask(self, image_size):
        """Project the four inside rim corners with the actual reset camera (including DR).

        The task instruction remains visible even when the robot occludes the opening.
        No cube pose, terminal image or gripper state participates in this projection.
        """
        h, w = image_size
        half = FRAME_INNER_HALF_M
        corners = np.array(
            [[half * x, half * y, FRAME_HEIGHT_M] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        )
        world = (
            self.data.xpos[self.frame_body]
            + corners @ self.data.xmat[self.frame_body].reshape(3, 3).T
        )
        cam = self.model.camera(CAMERA_NAMES["external"]).id
        eye = (world - self.data.cam_xpos[cam]) @ self.data.cam_xmat[cam].reshape(3, 3)
        if np.any(eye[:, 2] >= 0):
            raise ValueError("goal opening behind the external camera")
        f = 0.5 * h / np.tan(np.deg2rad(self.model.cam_fovy[cam]) / 2)
        uv = [(w - 1) / 2, (h - 1) / 2] + eye[:, :2] / (-eye[:, 2:]) * [f, -f]
        mask = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(mask, np.rint(uv * 16).astype(np.int32), 1, shift=4)
        return mask

    @property
    def gripper_position(self) -> NDArray:
        return self.data.site_xpos[self.gripper_site].copy()

    @property
    def cube_speed(self) -> float:
        return float(np.linalg.norm(self.data.qvel[self.cube_dadr : self.cube_dadr + 3]))

    @property
    def cube_half_extents(self) -> NDArray:
        return self.object_extent_along(np.eye(3))

    def object_extent_along(self, axes):
        """Support distance along world axes, for the rotated cube."""
        local = axes @ self.data.geom_xmat[self.cube_geom].reshape(3, 3)
        size = self.model.geom_size[self.cube_geom]
        return np.abs(local) @ size

    @property
    def frame_footprint(self) -> tuple[bool, bool]:
        """Whole object inside the opening; object centre above the frame's outer footprint."""
        frame_axes = self.data.xmat[self.frame_body].reshape(3, 3).T[:2]
        offset = self.data.geom_xpos[self.cube_geom] - self.data.xpos[self.frame_body]
        half_extents = self.object_extent_along(frame_axes)
        xy = np.abs(frame_axes @ offset)
        return bool(np.all(xy + half_extents <= FRAME_INNER_HALF_M)), bool(
            np.all(xy <= FRAME_OUTER_HALF_M)
        )

    @property
    def cube_inside_frame(self) -> bool:
        return self.frame_footprint[0]

    @property
    def cube_finger_contacts(self) -> NDArray:
        """Two current MuJoCo contact bits: fixed finger, moving finger. No palm or camera."""
        touching = set()
        for c in self.data.contact[: self.data.ncon]:
            if c.efc_address < 0 or c.dist > 0:
                continue
            if c.geom1 == self.cube_geom:
                touching.add(c.geom2)
            elif c.geom2 == self.cube_geom:
                touching.add(c.geom1)
        return np.array([not touching.isdisjoint(f) for f in self.finger_geoms], dtype=np.uint8)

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
