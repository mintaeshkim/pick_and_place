"""Scene properties randomized at reset: mass, contact friction, servo gains, cameras and light."""

import mujoco
import numpy as np
from numpy.typing import NDArray

from task.observations import CAMERAS
from task.world import CAMERA_NAMES, World

DYNAMICS_DR_RANGES = {
    "cube_mass_scale": [0.8, 1.2],
    "contact_friction_scale": [0.75, 1.25],
}
BASELINE_GAIN_DR = {"kp_scale": [0.8, 1.2], "kd_scale": [0.8, 1.2]}
ACTUATOR_DR_RANGES = {
    "arm": {"kp": [10.0, 25.0], "kd": [0.25, 2.5]},
    "gripper": {"kp": [20.0, 50.0], "kd": [1.5, 3.5]},
}
VISUAL_DR_RANGES = {
    "camera_translation_m": {"wrist": [0.005] * 3, "external": [0.030, 0.030, 0.020]},
    # Camera-local axes are right (pitch), up (yaw), and optical axis (roll).
    "camera_rotation_deg": {"wrist": [4.0] * 3, "external": [8.0, 8.0, 4.0]},
    "camera_fovy_deg": {"wrist": 3.0, "external": 4.0},
    "light_scale": [0.9, 1.1],
    "rgb_gain": [0.9, 1.1],
}


class CubeDynamicsRandomization:
    def __init__(self, world: World):
        self.world = world
        model = world.model
        self.cube = model.body(world.cube_body)
        self.nominal_mass = self.cube.mass.item()
        self.nominal_inertia = self.cube.inertia.copy()
        frame_geoms = np.flatnonzero(model.geom_bodyid == world.frame_body)
        geoms = {world.cube_geom, world.table_geom, *world.gripper_geoms, *frame_geoms}
        self.geom_ids = sorted(geoms)
        self.nominal_friction = model.geom_friction[self.geom_ids].copy()

    def reset(self, rng: np.random.Generator) -> None:
        mass_scale = rng.uniform(*DYNAMICS_DR_RANGES["cube_mass_scale"])
        friction_scale = rng.uniform(*DYNAMICS_DR_RANGES["contact_friction_scale"])
        self.cube.mass[:] = self.nominal_mass * mass_scale
        self.cube.inertia[:] = self.nominal_inertia * mass_scale
        # Scale both sides so MuJoCo's geom priority and mixing preserve the factor.
        model = self.world.model
        model.geom_friction[self.geom_ids] = self.nominal_friction * friction_scale
        center, extent = model.stat.center.copy(), model.stat.extent
        mujoco.mj_setConst(model, self.world.data)
        model.stat.center[:] = center
        model.stat.extent = extent


class ActuatorRandomization:
    def __init__(self, world: World, ranges: dict = ACTUATOR_DR_RANGES):
        self.model = world.model
        self.ids = world.actuators
        self.ranges = ranges
        self.nominal_kp = self.model.actuator_gainprm[self.ids, 0].copy()
        self.nominal_kd = -self.model.actuator_biasprm[self.ids, 2].copy()
        if "kp_scale" not in ranges:
            # Five arm joints followed by the gripper, in command order.
            groups = [ranges["arm"]] * 5 + [ranges["gripper"]]
            self.kp_bounds = np.array([group["kp"] for group in groups]).T
            self.kd_bounds = np.array([group["kd"] for group in groups]).T

    def reset(self, rng: np.random.Generator) -> None:
        if "kp_scale" in self.ranges:  # Published checkpoints: preserve their exact seeded draws.
            kp = self.nominal_kp * rng.uniform(*self.ranges["kp_scale"], size=self.ids.size)
            kd = self.nominal_kd * rng.uniform(*self.ranges["kd_scale"], size=self.ids.size)
        else:
            kp = rng.uniform(*self.kp_bounds)
            kd = rng.uniform(*self.kd_bounds)
        self.model.actuator_gainprm[self.ids, 0] = kp
        self.model.actuator_biasprm[self.ids, 1] = -kp
        self.model.actuator_biasprm[self.ids, 2] = -kd


class VisualRandomization:
    def __init__(self, model: mujoco.MjModel, ranges: dict = VISUAL_DR_RANGES):
        self.ranges = ranges
        self.cameras = [model.camera(CAMERA_NAMES[view]) for view in CAMERAS]
        self.camera_defaults = [
            (camera.pos.copy(), camera.quat.copy(), float(camera.fovy.item()))
            for camera in self.cameras
        ]
        self.lights = [
            (values, values.copy())
            for values in (
                model.light_diffuse,
                model.light_ambient,
                model.vis.headlight.diffuse,
                model.vis.headlight.ambient,
            )
        ]
        self.rgb_gain = np.ones((len(CAMERAS), 3, 1, 1), dtype=np.float32)

    def reset(self, rng: np.random.Generator) -> None:
        ranges = self.ranges
        for view, camera, (position, orientation, field_of_view) in zip(
            CAMERAS, self.cameras, self.camera_defaults, strict=True
        ):
            # Older checkpoints store one rotation and FOV range for both cameras.
            rotation = ranges["camera_rotation_deg"]
            fovy = ranges["camera_fovy_deg"]
            rotation = np.asarray(rotation[view] if isinstance(rotation, dict) else rotation)
            fovy = fovy[view] if isinstance(fovy, dict) else fovy
            translation = np.asarray(ranges["camera_translation_m"][view])
            camera.pos[:] = position + rng.uniform(-translation, translation, size=3)
            offset = np.empty(4)
            angles = np.deg2rad(rng.uniform(-rotation, rotation, size=3))
            mujoco.mju_euler2Quat(offset, angles, "xyz")
            mujoco.mju_mulQuat(camera.quat, orientation, offset)
            camera.fovy[:] = field_of_view + rng.uniform(-fovy, fovy)

        light_scale = rng.uniform(*ranges["light_scale"])
        for light, nominal in self.lights:
            light[:] = np.clip(nominal * light_scale, 0.0, 1.0)
        self.rgb_gain[:] = rng.uniform(*ranges["rgb_gain"], size=self.rgb_gain.shape)

    def apply_rgb_gain(self, rgb: NDArray) -> NDArray:
        return np.clip(np.rint(rgb * self.rgb_gain), 0, 255).astype(np.uint8)
