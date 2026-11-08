"""SO-101 transition replay and future-goal hindsight relabeling."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from pick_and_place.so101.history import HistoryEncoder


@dataclass(frozen=True, slots=True)
class EpisodeTransition:
    state: NDArray
    action: NDArray
    reward: float
    next_state: NDArray
    terminated: bool
    next_achieved_goal: NDArray


class ReplayBuffer:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        capacity: int,
        seed: int = 0,
    ):
        if capacity < 1:
            raise ValueError("replay capacity must be positive")
        self.capacity = capacity
        self.states = np.empty((capacity, state_dim), dtype=np.float32)
        self.actions = np.empty((capacity, action_dim), dtype=np.float32)
        self.rewards = np.empty((capacity, 1), dtype=np.float32)
        self.next_states = np.empty((capacity, state_dim), dtype=np.float32)
        self.terminated = np.empty((capacity, 1), dtype=np.float32)
        self.position = self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(
        self,
        state: NDArray,
        action: NDArray,
        reward: float,
        next_state: NDArray,
        terminated: bool,
    ) -> None:
        index = self.position
        self.states[index] = state
        self.actions[index] = action
        self.rewards[index] = reward
        self.next_states[index] = next_state
        self.terminated[index] = terminated
        self.position = (index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
        if self.size == 0:
            raise ValueError("cannot sample an empty replay buffer")
        indices = self.rng.integers(self.size, size=batch_size)
        arrays = {
            "state": self.states[indices],
            "action": self.actions[indices],
            "reward": self.rewards[indices],
            "next_state": self.next_states[indices],
            "terminated": self.terminated[indices],
        }
        return {name: torch.as_tensor(value, device=device) for name, value in arrays.items()}

    def state_dict(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "states": self.states[: self.size].copy(),
            "actions": self.actions[: self.size].copy(),
            "rewards": self.rewards[: self.size].copy(),
            "next_states": self.next_states[: self.size].copy(),
            "terminated": self.terminated[: self.size].copy(),
            "position": self.position,
            "size": self.size,
            "rng": self.rng.bit_generator.state,
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        if int(payload["capacity"]) != self.capacity:
            raise ValueError(
                f"checkpoint replay capacity {payload['capacity']} does not match {self.capacity}"
            )
        size = int(payload["size"])
        if size > self.capacity:
            raise ValueError(f"checkpoint replay size {size} exceeds capacity {self.capacity}")
        for name in ("states", "actions", "rewards", "next_states", "terminated"):
            target = getattr(self, name)
            source = np.asarray(payload[name])
            if source.shape != target[:size].shape:
                raise ValueError(f"invalid replay array shape for {name}: {source.shape}")
            target[:size] = source
        self.size = size
        self.position = int(payload["position"]) % self.capacity
        self.rng.bit_generator.state = payload["rng"]


def add_episode_with_hindsight(
    replay: ReplayBuffer,
    episode: list[EpisodeTransition],
    future_k: int,
    rng: np.random.Generator,
    normalize_goal: Callable[[NDArray], NDArray],
    compute_reward: Callable[[NDArray, NDArray], float],
) -> int:
    """Store real transitions plus ``future_k`` future-goal copies per transition."""
    if future_k < 0:
        raise ValueError("future_k must be non-negative")
    if not episode:
        return 0

    hindsight_count = 0
    for index, transition in enumerate(episode):
        replay.add(
            transition.state,
            transition.action,
            transition.reward,
            transition.next_state,
            transition.terminated,
        )
        for future_index in rng.integers(index, len(episode), size=future_k):
            goal = episode[int(future_index)].next_achieved_goal
            normalized_goal = normalize_goal(goal)
            replay.add(
                HistoryEncoder.replace_goal(transition.state, normalized_goal),
                transition.action,
                compute_reward(transition.next_achieved_goal, goal),
                HistoryEncoder.replace_goal(transition.next_state, normalized_goal),
                False,
            )
            hindsight_count += 1
    return hindsight_count
