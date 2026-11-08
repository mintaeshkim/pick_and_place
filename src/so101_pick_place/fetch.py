"""Thin adapter around the official FetchPickAndPlace-v4 environment."""

from typing import Any

import gymnasium as gym
import numpy as np
import torch
from numpy.typing import NDArray

FETCH_OBSERVATION_DIM = 25
FETCH_GOAL_DIM = 3
FETCH_STATE_DIM = FETCH_OBSERVATION_DIM + FETCH_GOAL_DIM
FETCH_ACTION_DIM = 4
FETCH_HORIZON = 50
FETCH_SUCCESS_RADIUS_M = 0.05


def make_fetch_env() -> gym.Env:
    try:
        import gymnasium_robotics
    except ImportError as error:
        raise ImportError("install Fetch support with: pip install -e '.[train]'") from error

    gym.register_envs(gymnasium_robotics)
    return gym.make("FetchPickAndPlace-v4", max_episode_steps=FETCH_HORIZON)


def fetch_policy_state(observation: dict[str, Any]) -> NDArray:
    state = np.asarray(observation["observation"], dtype=np.float32)
    goal = np.asarray(observation["desired_goal"], dtype=np.float32)
    if state.shape != (FETCH_OBSERVATION_DIM,) or goal.shape != (FETCH_GOAL_DIM,):
        raise ValueError("unexpected Fetch observation shape")
    return np.concatenate((state, goal), dtype=np.float32)


class RunningNormalizer:
    """Running mean and variance for canonical Fetch observation normalization."""

    def __init__(self, dimension: int, epsilon: float = 0.01, clip: float = 5.0):
        self.mean = np.zeros(dimension, dtype=np.float64)
        self.variance = np.ones(dimension, dtype=np.float64)
        self.count = 1e-4
        self.epsilon, self.clip = epsilon, clip

    def update(self, values: NDArray) -> None:
        values = np.asarray(values, dtype=np.float64).reshape(-1, self.mean.size)
        batch_count = len(values)
        if batch_count == 0:
            return
        batch_mean, batch_variance = values.mean(axis=0), values.var(axis=0)
        delta = batch_mean - self.mean
        total = self.count + batch_count
        second_moment = (
            self.variance * self.count
            + batch_variance * batch_count
            + delta**2 * self.count * batch_count / total
        )
        self.mean += delta * batch_count / total
        self.variance = second_moment / total
        self.count = total

    def normalize(self, values: NDArray) -> NDArray:
        values = (np.asarray(values) - self.mean) / (np.sqrt(self.variance) + self.epsilon)
        return np.clip(values, -self.clip, self.clip).astype(np.float32)

    def normalize_tensor(self, values: torch.Tensor) -> torch.Tensor:
        mean = torch.as_tensor(self.mean, dtype=values.dtype, device=values.device)
        std = torch.as_tensor(np.sqrt(self.variance), dtype=values.dtype, device=values.device)
        return ((values - mean) / (std + self.epsilon)).clamp(-self.clip, self.clip)

    def state_dict(self) -> dict[str, Any]:
        return {"mean": self.mean, "variance": self.variance, "count": self.count}

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        mean, variance = np.asarray(payload["mean"]), np.asarray(payload["variance"])
        if mean.shape != self.mean.shape or variance.shape != self.variance.shape:
            raise ValueError("normalizer dimensions do not match")
        self.mean[:], self.variance[:] = mean, variance
        self.count = float(payload["count"])


class FetchNormalizer:
    def __init__(self):
        self.observation = RunningNormalizer(FETCH_OBSERVATION_DIM)
        self.goal = RunningNormalizer(FETCH_GOAL_DIM)

    def update(self, observations: NDArray, achieved_goals: NDArray, desired_goal: NDArray) -> None:
        self.observation.update(observations)
        self.goal.update(np.vstack((np.asarray(desired_goal), achieved_goals)))

    def state(self, observation: dict[str, Any]) -> NDArray:
        raw = fetch_policy_state(observation)
        return np.concatenate(
            (
                self.observation.normalize(raw[:FETCH_OBSERVATION_DIM]),
                self.goal.normalize(raw[FETCH_OBSERVATION_DIM:]),
            ),
            dtype=np.float32,
        )

    def normalize_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        for key in ("state", "next_state"):
            state = batch[key]
            batch[key] = torch.cat(
                (
                    self.observation.normalize_tensor(state[:, :FETCH_OBSERVATION_DIM]),
                    self.goal.normalize_tensor(state[:, FETCH_OBSERVATION_DIM:]),
                ),
                dim=1,
            )
        return batch

    def state_dict(self) -> dict[str, Any]:
        return {
            "observation": self.observation.state_dict(),
            "goal": self.goal.state_dict(),
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        self.observation.load_state_dict(payload["observation"])
        self.goal.load_state_dict(payload["goal"])
