"""State-based SO-101 SAC+HER with direct joint delta actions."""

from dataclasses import replace
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from agent.goal import GoalSpec
from so101.config import ControlConfig, TaskConfig
from so101.contracts import Observation
from so101.env import ActionMode, PickAndPlaceEnv
from so101.normalization import JointPolicyCodec, PolicyCodec

BASE_OBSERVATION_DIM = 25
COMMAND_HISTORY_STEPS = 2

SO101_GOAL_SPEC = GoalSpec(
    observation_dim=BASE_OBSERVATION_DIM + 6 * COMMAND_HISTORY_STEPS,
    goal_dim=3,
    action_dim=6,
    horizon=250,
    success_radius=0.05,
)
SO101_CARTESIAN_SPEC = replace(SO101_GOAL_SPEC, action_dim=4)

SO101_TASK = TaskConfig(
    fps=25,
    episode_seconds=SO101_GOAL_SPEC.horizon / 25,
    air_goal_probability=0.5,
    min_start_goal_distance_m=0.05,
    success_radius_m=SO101_GOAL_SPEC.success_radius,
)

# Conservative placeholders until the real servo-response measurement replaces them.
SO101_CONTROL = ControlConfig(
    fps=SO101_TASK.fps,
    max_cartesian_velocity_m_s=(0.10, 0.10, 0.10),
    joint_command_latency_s=(1 / SO101_TASK.fps,) * 5,
    gripper_command_latency_s=2 / SO101_TASK.fps,
)
SO101_COMMAND_CONTROL = replace(SO101_CONTROL, joint_delta_reference="command")


class GoalObservationEncoder:
    """Measured state and issued commands, available in simulation and on hardware."""

    def __init__(self, fps: int, command_history_steps: int = COMMAND_HISTORY_STEPS):
        self.fps = fps
        self.previous_relative_position = np.zeros(3, dtype=np.float32)
        self.previous_detection = False
        self.command_history = np.zeros((command_history_steps, 6), dtype=np.float32)

    def reset(self, initial_command: NDArray) -> None:
        self.previous_detection = False
        self.command_history[:] = initial_command

    def record_command(self, command: NDArray) -> None:
        if len(self.command_history):
            self.command_history[1:] = self.command_history[:-1].copy()
            self.command_history[0] = command

    def encode(self, sample: Observation) -> NDArray:
        cube = sample.cube.position_m
        gripper = sample.gripper_position_m
        relative = cube - gripper
        relative_velocity = (
            (relative - self.previous_relative_position) * self.fps
            if sample.cube.detected and self.previous_detection
            else np.zeros(3, dtype=np.float32)
        )
        if sample.cube.detected:
            self.previous_relative_position = relative.copy()
        self.previous_detection = sample.cube.detected
        return np.concatenate(
            (
                gripper,
                cube,
                relative,
                sample.joint_position_deg,
                sample.joint_velocity_deg_s,
                [sample.gripper_opening],
                relative_velocity,
                [float(sample.cube.detected), sample.cube.confidence],
                self.command_history.ravel(),
            ),
            dtype=np.float32,
        )


class SO101GoalEnv(gym.Env):
    """Expose only quantities available from camera, encoders, and calibrated FK."""

    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": SO101_TASK.fps}

    def __init__(
        self,
        observation_source: str = "oracle",
        image_size: tuple[int, int] = (120, 160),
        task: TaskConfig = SO101_TASK,
        control: ControlConfig = SO101_CONTROL,
        action_mode: ActionMode = "joint",
        command_history_steps: int = COMMAND_HISTORY_STEPS,
        command_change_weight: float = 0.0,
    ):
        super().__init__()
        if task.fps != control.fps:
            raise ValueError("task and control fps must match")
        if round(task.episode_seconds * task.fps) != SO101_GOAL_SPEC.horizon:
            raise ValueError(f"task must use the {SO101_GOAL_SPEC.horizon}-step horizon")
        if not np.isfinite(task.success_radius_m) or task.success_radius_m <= 0:
            raise ValueError("success radius must be finite and positive")
        if command_history_steps not in (0, COMMAND_HISTORY_STEPS):
            raise ValueError("command history must contain zero or two issued commands")
        if not np.isfinite(command_change_weight) or command_change_weight < 0:
            raise ValueError("command-change weight must be finite and nonnegative")
        if command_change_weight and command_history_steps != COMMAND_HISTORY_STEPS:
            raise ValueError("command-change cost requires two issued-command observations")
        if control.joint_delta_reference == "command" and (
            action_mode != "joint" or command_history_steps != COMMAND_HISTORY_STEPS
        ):
            raise ValueError("command-relative actions require joint mode and two issued commands")

        self.goal_spec = replace(
            SO101_GOAL_SPEC if action_mode == "joint" else SO101_CARTESIAN_SPEC,
            observation_dim=BASE_OBSERVATION_DIM + 6 * command_history_steps,
            success_radius=task.success_radius_m,
        )
        self.base = PickAndPlaceEnv(
            task=task,
            control=control,
            image_size=image_size,
            observation_source=observation_source,
            include_pixels=False,
            action_mode=action_mode,
        )
        self.task, self.control_config = task, control
        self.command_change_weight = command_change_weight
        self.command_change_scale = np.r_[
            np.rad2deg(control.max_joint_delta_rad), (control.gripper_max - control.gripper_min) / 2
        ]
        self.codec = (
            JointPolicyCodec(control) if action_mode == "joint" else PolicyCodec(task, control)
        )
        self.max_cartesian_delta_m = np.asarray(control.max_cartesian_velocity_m_s) / control.fps
        self.action_space = spaces.Box(-1.0, 1.0, (self.goal_spec.action_dim,), np.float32)
        self.observation_space = spaces.Dict(
            {
                "observation": spaces.Box(
                    -np.inf, np.inf, (self.goal_spec.observation_dim,), np.float32
                ),
                "achieved_goal": spaces.Box(
                    -np.inf, np.inf, (self.goal_spec.goal_dim,), np.float32
                ),
                "desired_goal": spaces.Box(-np.inf, np.inf, (self.goal_spec.goal_dim,), np.float32),
            }
        )
        self.encoder = GoalObservationEncoder(task.fps, command_history_steps)

    def _observation(self, raw_state: NDArray) -> dict[str, NDArray]:
        sample = Observation.from_vector(raw_state, self.base.steps / self.task.fps)
        observation = self.encoder.encode(sample)
        return {
            "observation": observation,
            "achieved_goal": sample.cube.position_m.copy(),
            "desired_goal": self.base.goal_xyz.astype(np.float32),
        }

    def compute_reward(self, achieved_goal: NDArray, desired_goal: NDArray) -> float | NDArray:
        """Goal-dependent reward; transition-specific command costs are added separately."""
        distance = np.linalg.norm(np.asarray(achieved_goal) - np.asarray(desired_goal), axis=-1)
        reward = np.where(distance <= self.goal_spec.success_radius, 0.0, -1.0)
        return float(reward) if reward.ndim == 0 else reward.astype(np.float32)

    def command_change_cost(self, observations: NDArray) -> float | NDArray:
        """Normalized issued-target changes, observable without hidden actuator state."""
        observations = np.asarray(observations, dtype=np.float64)
        if not self.command_change_weight:
            cost = np.zeros(observations.shape[:-1])
        else:
            change = (
                observations[..., 25:31] - observations[..., 31:37]
            ) / self.command_change_scale
            cost = self.command_change_weight * np.sum(change**2, axis=-1)
        return float(cost) if cost.ndim == 0 else cost.astype(np.float32)

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, NDArray], dict[str, Any]]:
        super().reset(seed=seed)
        raw, info = self.base.reset(seed=seed, options=options)
        self.encoder.reset(self.base.world.joint_state())
        observation = self._observation(raw["state"])
        return observation, info

    def step(self, action: NDArray) -> tuple[dict[str, NDArray], float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (self.goal_spec.action_dim,):
            raise ValueError(f"action must have shape ({self.goal_spec.action_dim},)")
        action = np.clip(action, -1.0, 1.0)
        raw_action = self.codec.decode_action(action).as_vector()
        raw, _, terminated, truncated, info = self.base.step(raw_action)
        self.encoder.record_command(np.r_[info["joint_target_deg"], info["gripper_target"]])
        observation = self._observation(raw["state"])
        goal_reward = self.compute_reward(observation["achieved_goal"], observation["desired_goal"])
        cost = self.command_change_cost(observation["observation"])
        reward = goal_reward - cost
        info.update(goal_reward=goal_reward, command_change_cost=cost, reward_offset=-cost)
        info["normalized_action"] = action.copy()
        info["raw_action"] = raw_action
        return observation, reward, terminated, truncated, info

    def render(self) -> NDArray:
        return self.base.render()

    def close(self) -> None:
        self.base.close()
