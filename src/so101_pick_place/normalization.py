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
                self.control.gripper_min,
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
                self.control.gripper_max,
                *self.task.goal_xyz_high_m,
            ],
            dtype=np.float32,
        )

    @property
    def max_joint_delta_deg(self) -> NDArray:
        return np.asarray(self.control.max_velocity_deg_s, dtype=np.float32) / self.control.fps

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

    def decode_action(self, action: NDArray) -> JointAction:
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (JointAction.SIZE,):
            raise ValueError(f"normalized action must have shape ({JointAction.SIZE},)")
        action = np.clip(action, -1.0, 1.0)
        gripper = self.control.gripper_min + 0.5 * (action[5] + 1.0) * (
            self.control.gripper_max - self.control.gripper_min
        )
        return JointAction(action[:5] * self.max_joint_delta_deg, float(gripper))

    def encode_action(self, action: JointAction) -> NDArray:
        gripper = (
            2.0
            * (
                (action.gripper_target - self.control.gripper_min)
                / (self.control.gripper_max - self.control.gripper_min)
            )
            - 1.0
        )
        return np.clip(
            np.append(action.delta_q_deg / self.max_joint_delta_deg, gripper), -1.0, 1.0
        ).astype(np.float32)


class NormalizedEnv(gym.Wrapper):
    """Expose normalized policy I/O while retaining raw values in ``info``."""

    def __init__(self, env: gym.Env, codec: PolicyCodec | None = None):
        super().__init__(env)
        self.codec = codec or PolicyCodec(env.unwrapped.task, env.unwrapped.control_config)
        observation_spaces = dict(env.observation_space.spaces)
        observation_spaces["state"] = spaces.Box(-1.0, 1.0, (Observation.SIZE,), np.float32)
        self.observation_space = spaces.Dict(observation_spaces)
        self.action_space = spaces.Box(-1.0, 1.0, (JointAction.SIZE,), np.float32)

    def _observation(self, observation: dict[str, NDArray]) -> dict[str, NDArray]:
        result = dict(observation)
        result["state"] = self.codec.normalize_observation(observation["state"])
        return result

    def reset(self, **kwargs: Any) -> tuple[dict[str, NDArray], dict[str, Any]]:
        observation, info = self.env.reset(**kwargs)
        return self._observation(observation), info

    def step(self, action: NDArray) -> tuple[dict[str, NDArray], float, bool, bool, dict[str, Any]]:
        raw_action = self.codec.decode_action(action).as_vector()
        observation, reward, terminated, truncated, info = self.env.step(raw_action)
        info["raw_action"] = raw_action
        return self._observation(observation), reward, terminated, truncated, info
