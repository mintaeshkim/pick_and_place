"""Recent normalized observations and actions for training and deployment."""

from collections import deque
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from so101_pick_place.contracts import JointAction, Observation


class HistoryEncoder:
    def __init__(self, length: int = 3):
        if length < 1:
            raise ValueError("history length must be positive")
        self.length = length
        self.observations: deque[NDArray] = deque(maxlen=length)
        self.actions: deque[NDArray] = deque(maxlen=max(1, length - 1))

    @property
    def size(self) -> int:
        return (
            self.length * Observation.CORE_SIZE
            + (self.length - 1) * JointAction.SIZE
            + Observation.GOAL_SIZE
        )

    @property
    def initialized(self) -> bool:
        return len(self.observations) == self.length

    def reset(self, observation: NDArray) -> NDArray:
        observation = self._observation(observation)
        self.observations = deque(
            (observation.copy() for _ in range(self.length)), maxlen=self.length
        )
        self.actions = deque(
            (np.zeros(JointAction.SIZE, dtype=np.float32) for _ in range(self.length - 1)),
            maxlen=max(1, self.length - 1),
        )
        return self.vector()

    def append(self, observation: NDArray, previous_action: NDArray) -> NDArray:
        if not self.initialized:
            raise RuntimeError("history must be reset before append")
        action = np.asarray(previous_action, dtype=np.float32)
        if action.shape != (JointAction.SIZE,):
            raise ValueError(f"action must have shape ({JointAction.SIZE},)")
        self.observations.append(self._observation(observation).copy())
        if self.length > 1:
            self.actions.append(action.copy())
        return self.vector()

    def vector(self) -> NDArray:
        if not self.initialized:
            raise RuntimeError("history is not initialized")
        values = [value[: Observation.CORE_SIZE] for value in self.observations]
        if self.length > 1:
            values.extend(self.actions)
        values.append(self.observations[-1][-Observation.GOAL_SIZE :])
        return np.concatenate(values, dtype=np.float32)

    @staticmethod
    def replace_goal(state: NDArray, goal: NDArray) -> NDArray:
        """Return a policy state conditioned on a different normalized goal."""
        state = np.asarray(state, dtype=np.float32).copy()
        goal = np.asarray(goal, dtype=np.float32)
        if goal.shape != (Observation.GOAL_SIZE,):
            raise ValueError(f"goal must have shape ({Observation.GOAL_SIZE},)")
        state[-Observation.GOAL_SIZE :] = goal
        return state

    @staticmethod
    def _observation(value: NDArray) -> NDArray:
        value = np.asarray(value, dtype=np.float32)
        if value.shape != (Observation.SIZE,):
            raise ValueError(f"observation must have shape ({Observation.SIZE},)")
        return value


class HistoryEnv(gym.Wrapper):
    """Replace normalized current state with a fixed recent-history vector."""

    def __init__(self, env: gym.Env, length: int = 3):
        super().__init__(env)
        self.encoder = HistoryEncoder(length)
        observation_spaces = dict(env.observation_space.spaces)
        observation_spaces["state"] = spaces.Box(-1.0, 1.0, (self.encoder.size,), np.float32)
        self.observation_space = spaces.Dict(observation_spaces)

    def _replace(self, observation: dict[str, NDArray], state: NDArray) -> dict[str, NDArray]:
        result = dict(observation)
        result["state"] = state
        return result

    def reset(self, **kwargs: Any) -> tuple[dict[str, NDArray], dict[str, Any]]:
        observation, info = self.env.reset(**kwargs)
        return self._replace(observation, self.encoder.reset(observation["state"])), info

    def step(self, action: NDArray) -> tuple[dict[str, NDArray], float, bool, bool, dict[str, Any]]:
        observation, reward, terminated, truncated, info = self.env.step(action)
        executed = np.asarray(info.get("executed_action_normalized", action), dtype=np.float32)
        state = self.encoder.append(observation["state"], executed)
        return self._replace(observation, state), reward, terminated, truncated, info
