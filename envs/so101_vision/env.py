"""The green-frame task with RGB actor observations."""

import numpy as np
from gymnasium import spaces

from envs.so101_state.config import ControlConfig, TaskConfig
from envs.so101_state.env import SO101_CONTROL, SO101_TASK, SO101GoalEnv
from envs.so101_vision.observation import (
    DEPTH_MAX_MM,
    DEPTH_SHAPE,
    PROPRIO_DIM,
    RGB_SHAPE,
    VisionObservation,
)
from envs.so101_vision.randomization import VISUAL_DR_RANGES, VisualRandomization
from envs.so101_vision.scene import (
    CAMERA_NAMES,
    RENDER_SIZES,
    render_config,
    render_views,
)


class SO101VisionEnv(SO101GoalEnv):
    def __init__(
        self,
        *,
        task: TaskConfig = SO101_TASK,
        control: ControlConfig = SO101_CONTROL,
        external_camera_height_m: float | None = None,
        visual_dr: bool | dict = False,
        external_depth: bool = False,
        dynamics_dr: bool = False,
        actuator_dr: bool = False,
    ):
        self.render_sizes = RENDER_SIZES
        super().__init__(
            task=task,
            control=control,
            render_mode="rgb_array",
            image_size=self.render_sizes["external"],
            dynamics_dr=dynamics_dr,
            actuator_dr=actuator_dr,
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
        self.render_config = render_config(self)
        self.encode_actor = VisionObservation(self.control_config)
        self.external_depth = external_depth
        ranges = visual_dr if isinstance(visual_dr, dict) else VISUAL_DR_RANGES
        self.randomization = VisualRandomization(model, ranges) if visual_dr else None
        self.visual_rng = np.random.default_rng()
        actor_spaces = {
            "rgb": spaces.Box(0, 255, RGB_SHAPE, np.uint8),
            "proprio": spaces.Box(-1, 1, (PROPRIO_DIM,), np.float32),
        }
        if external_depth:
            actor_spaces["depth"] = spaces.Box(0, DEPTH_MAX_MM, DEPTH_SHAPE, np.int16)
        self.observation_space = spaces.Dict(
            {
                **self.observation_space.spaces,
                "actor": spaces.Dict(actor_spaces),
            }
        )

    def reset(self, seed=None, options=None):
        if seed is not None:
            # Keep the visual DR stream unchanged for existing evaluation seeds.
            visual_seed = np.random.SeedSequence(seed).spawn(4)[0]
            self.visual_rng = np.random.default_rng(visual_seed)
        if self.randomization is not None:
            self.randomization.reset(self.visual_rng)
        return super().reset(seed=seed, options=options)

    def _observation(self):
        observation, info = super()._observation()
        self.rgb_frames = render_views(self, self.render_sizes)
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
        if self.randomization is not None:
            actor = observation["actor"]
            actor["rgb"] = self.randomization.apply_rgb_gain(actor["rgb"])
        return observation, info
