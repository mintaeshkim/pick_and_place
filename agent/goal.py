"""Shared goal-observation contract and running normalization."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class GoalSpec:
    observation_dim: int = 25
    goal_dim: int = 3
    action_dim: int = 4
    horizon: int = 50
    success_radius: float = 0.05
    terminal_success: bool = False

    @property
    def state_dim(self) -> int:
        return self.observation_dim + self.goal_dim


def goal_policy_state(observation: dict[str, Any], spec: GoalSpec) -> NDArray:
    state = np.asarray(observation["observation"], dtype=np.float32)
    goal = np.asarray(observation["desired_goal"], dtype=np.float32)
    if state.shape[-1:] != (spec.observation_dim,) or goal.shape != (
        *state.shape[:-1],
        spec.goal_dim,
    ):
        raise ValueError("unexpected goal-environment observation shape")
    return np.concatenate((state, goal), axis=-1, dtype=np.float32)


class RunningNormalizer:
    def __init__(self, dimension: int, epsilon: float = 0.01, clip: float = 5.0):
        self.mean = np.zeros(dimension, dtype=np.float64)
        self.variance = np.ones(dimension, dtype=np.float64)
        self.count = 1e-4
        self.epsilon, self.clip = epsilon, clip

    def update(self, values: NDArray) -> None:
        values = np.asarray(values, dtype=np.float64).reshape(-1, self.mean.size)
        if len(values) == 0:
            return
        batch_mean, batch_variance = values.mean(axis=0), values.var(axis=0)
        delta = batch_mean - self.mean
        total = self.count + len(values)
        second_moment = (
            self.variance * self.count
            + batch_variance * len(values)
            + delta**2 * self.count * len(values) / total
        )
        self.mean += delta * len(values) / total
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


class GoalNormalizer:
    def __init__(self, spec: GoalSpec):
        self.spec = spec
        self.observation = RunningNormalizer(spec.observation_dim)
        self.goal = RunningNormalizer(spec.goal_dim)

    def update(self, observations: NDArray, achieved_goals: NDArray, desired_goal: NDArray) -> None:
        self.observation.update(observations)
        self.goal.update(np.vstack((np.asarray(desired_goal), achieved_goals)))

    def state(self, observation: dict[str, Any]) -> NDArray:
        raw = goal_policy_state(observation, self.spec)
        return np.concatenate(
            (
                self.observation.normalize(raw[..., : self.spec.observation_dim]),
                self.goal.normalize(raw[..., self.spec.observation_dim :]),
            ),
            axis=-1,
            dtype=np.float32,
        )

    def normalize_state_tensor(self, state: torch.Tensor) -> torch.Tensor:
        split = self.spec.observation_dim
        return torch.cat(
            (
                self.observation.normalize_tensor(state[..., :split]),
                self.goal.normalize_tensor(state[..., split:]),
            ),
            dim=-1,
        )

    def normalize_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        for key in ("state", "next_state"):
            batch[key] = self.normalize_state_tensor(batch[key])
        return batch

    def state_dict(self) -> dict[str, Any]:
        return {
            "observation": self.observation.state_dict(),
            "goal": self.goal.state_dict(),
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        self.observation.load_state_dict(payload["observation"])
        self.goal.load_state_dict(payload["goal"])
