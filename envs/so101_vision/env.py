"""The green-frame task with RGB actor observations."""

import numpy as np
from gymnasium import spaces

from envs.so101_state.env import SO101GoalEnv
from envs.so101_vision.observation import PROPRIO_DIM, RGB_SHAPE, VisionObservation
from envs.so101_vision.randomization import (
    GRIPPER_ROBUSTNESS_DELAY_STEPS,
    ActuatorRandomization,
    CommandLatencyRandomization,
    CubeDynamicsRandomization,
    VisualRandomization,
)
from envs.so101_vision.scene import RENDER_SIZE, render_views


class SO101VisionEnv(SO101GoalEnv):
    def __init__(
        self,
        *,
        visual_dr: bool = False,
        dynamics_dr: bool = False,
        actuator_dr: bool = False,
        latency_dr: bool = False,
        gripper_delay_steps: int | None = None,
    ):
        if gripper_delay_steps is not None and (
            not latency_dr or gripper_delay_steps not in GRIPPER_ROBUSTNESS_DELAY_STEPS
        ):
            raise ValueError("a fixed gripper delay requires latency DR and a robustness delay")
        super().__init__(render_mode="rgb_array", image_size=RENDER_SIZE)
        self.encode_actor = VisionObservation(self.control_config)
        self.randomization = VisualRandomization(self.world.model) if visual_dr else None
        self.visual_rng = np.random.default_rng()
        self.dynamics = CubeDynamicsRandomization(self.world) if dynamics_dr else None
        self.dynamics_rng = np.random.default_rng()
        self.actuation = ActuatorRandomization(self.world) if actuator_dr else None
        self.actuator_rng = np.random.default_rng()
        self.latency = (
            CommandLatencyRandomization(self.world, gripper_delay_steps) if latency_dr else None
        )
        self.latency_rng = np.random.default_rng()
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

    def reset(self, seed=None, options=None):
        if seed is not None:
            # Keep the existing streams in the same order.
            sequence = np.random.SeedSequence(seed)
            visual_seed, dynamics_seed, actuator_seed, latency_seed = sequence.spawn(4)
            self.visual_rng = np.random.default_rng(visual_seed)
            self.dynamics_rng = np.random.default_rng(dynamics_seed)
            self.actuator_rng = np.random.default_rng(actuator_seed)
            self.latency_rng = np.random.default_rng(latency_seed)
        if self.dynamics is not None:
            self.dynamics.reset(self.dynamics_rng)
        if self.randomization is not None:
            self.randomization.reset(self.visual_rng)
        if self.actuation is not None:
            self.actuation.reset(self.actuator_rng)
        if self.latency is not None:
            self.latency.reset(self.latency_rng)
        return super().reset(seed=seed, options=options)

    def _observation(self):
        observation, info = super()._observation()
        observation["actor"] = self.encode_actor(
            render_views(self), self.world.joint_state(), self.encoder.command_history
        )
        if self.randomization is not None:
            actor = observation["actor"]
            actor["rgb"] = self.randomization.apply_rgb_gain(actor["rgb"])
        return observation, info
