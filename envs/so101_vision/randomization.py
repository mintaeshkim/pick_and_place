"""Camera, lighting, and RGB changes sampled once per episode."""

import mujoco
import numpy as np
from numpy.typing import NDArray

from envs.so101_vision.observation import CAMERAS
from envs.so101_vision.scene import CAMERA_NAMES

VISUAL_DR_RANGES = {
    "camera_translation_m": {"wrist": 0.003, "external": 0.010},
    "camera_rotation_deg": 3.0,
    "camera_fovy_deg": 2.0,
    "light_scale": [0.9, 1.1],
    "rgb_gain": [0.9, 1.1],
}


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
