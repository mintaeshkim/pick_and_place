"""One policy normalization contract shared by training and deployment."""

from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from so101_pick_place.config import ControlConfig, TaskConfig
from so101_pick_place.contracts import JointAction, Observation


@dataclass(frozen=True, slots=True)
class PolicyCodec:
    task: TaskConfig = field(default_factory=TaskConfig)
    control: ControlConfig = field(default_factory=ControlConfig)

    @property
    def state_low(self) -> NDArray:
        return np.array(
            [
                *self.control.workspace_low_m,
                0.0,
                0.0,
                *self.control.joint_min_deg,
                *(-np.asarray(self.control.max_velocity_deg_s)),
                self.control.gripper_min,
                *self.control.workspace_low_m,
                *self.task.goal_xyz_low_m,
            ],
            dtype=np.float32,
        )

    @property
    def state_high(self) -> NDArray:
        return np.array(
            [
                *self.control.workspace_high_m,
                1.0,
                1.0,
                *self.control.joint_max_deg,
                *self.control.max_velocity_deg_s,
                self.control.gripper_max,
                *self.control.workspace_high_m,
                *self.task.goal_xyz_high_m,
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _normalize(value: NDArray, low: NDArray, high: NDArray) -> NDArray:
        return np.clip(2.0 * (value - low) / (high - low) - 1.0, -1.0, 1.0).astype(np.float32)

    @staticmethod
    def _denormalize(value: NDArray, low: NDArray, high: NDArray) -> NDArray:
        return (low + 0.5 * (np.clip(value, -1.0, 1.0) + 1.0) * (high - low)).astype(np.float32)

    def normalize_observation(self, state: NDArray) -> NDArray:
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (Observation.SIZE,):
            raise ValueError(f"state must have shape ({Observation.SIZE},)")
        return self._normalize(state, self.state_low, self.state_high)

    def denormalize_observation(self, state: NDArray) -> NDArray:
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (Observation.SIZE,):
            raise ValueError(f"state must have shape ({Observation.SIZE},)")
        return self._denormalize(state, self.state_low, self.state_high)

    def normalize_goal(self, goal_xyz_m: NDArray) -> NDArray:
        goal = np.asarray(goal_xyz_m, dtype=np.float32)
        if goal.shape != (Observation.GOAL_SIZE,):
            raise ValueError(f"goal must have shape ({Observation.GOAL_SIZE},)")
        low = np.asarray(self.task.goal_xyz_low_m, dtype=np.float32)
        high = np.asarray(self.task.goal_xyz_high_m, dtype=np.float32)
        return self._normalize(goal, low, high)

    def joint_delta_bounds(self, state: NDArray) -> tuple[NDArray, NDArray]:
        """Feasible per-step deltas from the measured position and last applied velocity."""
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (Observation.SIZE,):
            raise ValueError(f"state must have shape ({Observation.SIZE},)")
        dt = 1.0 / self.control.fps
        q = state[Observation.JOINT_POSITION]
        previous_velocity = state[Observation.JOINT_VELOCITY]
        velocity_limit = np.asarray(self.control.max_velocity_deg_s, dtype=np.float32)
        acceleration = np.asarray(self.control.max_acceleration_deg_s2, dtype=np.float32)
        acceleration_step = acceleration * dt
        lower_velocity = np.maximum(-velocity_limit, previous_velocity - acceleration_step)
        upper_velocity = np.minimum(velocity_limit, previous_velocity + acceleration_step)
        joint_min = np.asarray(self.control.joint_min_deg, dtype=np.float32)
        joint_max = np.asarray(self.control.joint_max_deg, dtype=np.float32)

        # Keep every selected velocity inside the set that can stop before a joint limit.
        # The extra v*dt term makes this conservative for discrete control steps.
        tracking_margin = velocity_limit * dt
        distance_to_min = np.maximum(q - joint_min - tracking_margin, 0.0)
        distance_to_max = np.maximum(joint_max - q - tracking_margin, 0.0)
        braking_low = acceleration_step - np.sqrt(
            acceleration_step**2 + 2.0 * acceleration * distance_to_min
        )
        braking_high = -acceleration_step + np.sqrt(
            acceleration_step**2 + 2.0 * acceleration * distance_to_max
        )
        lower_velocity = np.maximum(lower_velocity, braking_low)
        upper_velocity = np.minimum(upper_velocity, braking_high)

        lower = np.maximum(lower_velocity * dt, joint_min - q)
        upper = np.minimum(upper_velocity * dt, joint_max - q)
        infeasible = lower > upper
        if np.any(infeasible):
            # Servo tracking can enter a state where respecting both the position and
            # acceleration bound is impossible. Collapse that axis to the safest brake.
            emergency = np.where(previous_velocity >= 0.0, upper, lower)
            lower = np.where(infeasible, emergency, lower)
            upper = np.where(infeasible, emergency, upper)
        return lower.astype(np.float32), upper.astype(np.float32)

    def decode_action(self, action: NDArray, state: NDArray) -> JointAction:
        """Map actor output directly onto the state's feasible joint-delta interval."""
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (JointAction.SIZE,):
            raise ValueError(f"normalized action must have shape ({JointAction.SIZE},)")
        action = np.clip(action, -1.0, 1.0)
        low, high = self.joint_delta_bounds(state)
        delta = low + 0.5 * (action[:5] + 1.0) * (high - low)
        gripper = self.control.gripper_min + 0.5 * (action[5] + 1.0) * (
            self.control.gripper_max - self.control.gripper_min
        )
        return JointAction(delta, float(gripper))

    def encode_action(self, action: JointAction, state: NDArray) -> NDArray:
        """Invert ``decode_action`` for the action actually executed after FK safety."""
        low, high = self.joint_delta_bounds(state)
        width = high - low
        fraction = np.divide(
            action.delta_q_deg - low,
            width,
            out=np.full_like(width, 0.5),
            where=width > 1e-8,
        )
        joint = 2.0 * fraction - 1.0
        gripper = (
            2.0
            * (
                (action.gripper_target - self.control.gripper_min)
                / (self.control.gripper_max - self.control.gripper_min)
            )
            - 1.0
        )
        return np.clip(np.append(joint, gripper), -1.0, 1.0).astype(np.float32)


class NormalizedEnv(gym.Wrapper):
    """Expose normalized policy I/O while retaining raw values in ``info``."""

    def __init__(self, env: gym.Env, codec: PolicyCodec | None = None):
        super().__init__(env)
        self.codec = codec or PolicyCodec(env.unwrapped.task, env.unwrapped.control_config)
        observation_spaces = dict(env.observation_space.spaces)
        observation_spaces["state"] = spaces.Box(-1.0, 1.0, (Observation.SIZE,), np.float32)
        self.observation_space = spaces.Dict(observation_spaces)
        self.action_space = spaces.Box(-1.0, 1.0, (JointAction.SIZE,), np.float32)
        self._raw_state: NDArray | None = None

    def _observation(self, observation: dict[str, NDArray]) -> dict[str, NDArray]:
        result = dict(observation)
        result["state"] = self.codec.normalize_observation(observation["state"])
        return result

    def reset(self, **kwargs: Any) -> tuple[dict[str, NDArray], dict[str, Any]]:
        observation, info = self.env.reset(**kwargs)
        self._raw_state = observation["state"].copy()
        return self._observation(observation), info

    def step(self, action: NDArray) -> tuple[dict[str, NDArray], float, bool, bool, dict[str, Any]]:
        if self._raw_state is None:
            raise RuntimeError("environment must be reset before stepping")
        previous_state = self._raw_state
        raw_action = self.codec.decode_action(action, previous_state).as_vector()
        observation, reward, terminated, truncated, info = self.env.step(raw_action)
        info["raw_action"] = raw_action
        executed = JointAction.from_array(info["executed_action"])
        info["executed_action_normalized"] = self.codec.encode_action(executed, previous_state)
        self._raw_state = observation["state"].copy()
        return self._observation(observation), reward, terminated, truncated, info
