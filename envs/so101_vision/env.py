"""The green-frame task with RGB actor observations."""

import numpy as np
from gymnasium import spaces

from envs.so101_state.env import SO101GoalEnv
from envs.so101_vision.observation import PROPRIO_DIM, RGB_SHAPE, VisionObservation
from envs.so101_vision.scene import ASSETS, RENDER_SIZE, render_views


class SO101VisionEnv(SO101GoalEnv):
    def __init__(self):
        super().__init__(render_mode="rgb_array", image_size=RENDER_SIZE, assets_dir=ASSETS)
        self.encode_actor = VisionObservation(self.control_config)
        self.observation_space = spaces.Dict(
            {
                **self.observation_space.spaces,
                "actor": spaces.Dict(
                    {
                        "rgb": spaces.Box(0, 255, RGB_SHAPE, np.uint8),
                        "proprio": spaces.Box(-1, 1, (PROPRIO_DIM,), np.float32),
                    }
                ),
            }
        )

    def _observation(self):
        observation, info = super()._observation()
        observation["actor"] = self.encode_actor(
            render_views(self), self.world.joint_state(), self.encoder.command_history
        )
        return observation, info
