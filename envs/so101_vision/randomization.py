"""Appearance and physics changes sampled once per episode."""

import mujoco
import numpy as np
from numpy.typing import NDArray

from envs.so101_state.simulation import World
from envs.so101_vision.observation import CAMERAS
from envs.so101_vision.scene import CAMERA_NAMES

VISUAL_DR_RANGES = {
    "camera_translation_m": {"wrist": 0.003, "external": 0.010},
    "camera_rotation_deg": 3.0,
    "camera_fovy_deg": 2.0,
    "light_scale": [0.7, 1.3],
    "rgb_gain": [0.9, 1.1],
}
DYNAMICS_DR_RANGES = {
    "cube_mass_scale": [0.8, 1.2],
    "contact_friction_scale": [0.75, 1.25],
}
ACTUATOR_DR_RANGES = {
    "kp_scale": [0.8, 1.2],
    "kd_scale": [0.8, 1.2],
}
LATENCY_DR_RANGES = {"joint_offset_steps": [-1, 1], "gripper_delay_steps": [0, 1]}
GRIPPER_ROBUSTNESS_DELAY_STEPS = (2, 3)


class VisualRandomization:
    def __init__(self, model: mujoco.MjModel):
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
        ranges = VISUAL_DR_RANGES
        rotation = ranges["camera_rotation_deg"]
        fovy = ranges["camera_fovy_deg"]
        for view, camera, (position, orientation, field_of_view) in zip(
            CAMERAS, self.cameras, self.camera_defaults, strict=True
        ):
            translation = ranges["camera_translation_m"][view]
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
        # Keep the XML's view bounds when refreshing the model's mass constants.
        model.stat.center[:] = center
        model.stat.extent = extent


class ActuatorRandomization:
    def __init__(self, world: World):
        self.model = world.model
        self.ids = world.actuators
        self.nominal_kp = self.model.actuator_gainprm[self.ids, 0].copy()
        self.nominal_kd = -self.model.actuator_biasprm[self.ids, 2].copy()

    def reset(self, rng: np.random.Generator) -> None:
        kp = self.nominal_kp * rng.uniform(*ACTUATOR_DR_RANGES["kp_scale"], size=self.ids.size)
        kd = self.nominal_kd * rng.uniform(*ACTUATOR_DR_RANGES["kd_scale"], size=self.ids.size)
        self.model.actuator_gainprm[self.ids, 0] = kp
        self.model.actuator_biasprm[self.ids, 1] = -kp
        self.model.actuator_biasprm[self.ids, 2] = -kd


class CommandLatencyRandomization:
    def __init__(self, world: World, gripper_delay_steps: int | None = None):
        self.world = world
        self.nominal_steps = np.array(world.command_delay_steps)
        self.gripper_delay_steps = gripper_delay_steps

    def reset(self, rng: np.random.Generator) -> None:
        joint = rng.integers(*LATENCY_DR_RANGES["joint_offset_steps"], endpoint=True)
        gripper = rng.choice(LATENCY_DR_RANGES["gripper_delay_steps"])
        delays = self.nominal_steps.copy()
        delays[:-1] += joint
        delays[-1] = gripper if self.gripper_delay_steps is None else self.gripper_delay_steps
        self.world.command_delay_steps[:] = np.maximum(delays, 0).tolist()
