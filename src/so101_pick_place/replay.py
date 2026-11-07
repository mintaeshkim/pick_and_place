"""Compact replay buffer for online off-policy training."""

from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray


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


def sample_mixed(
    replay: ReplayBuffer,
    success_replay: ReplayBuffer,
    batch_size: int,
    success_fraction: float,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Sample a fixed share from successful episodes once one is available."""
    if not 0 <= success_fraction <= 1:
        raise ValueError("success replay fraction must be between zero and one")
    success_count = round(batch_size * success_fraction) if success_replay.size else 0
    regular = replay.sample(batch_size - success_count, device)
    if success_count == 0:
        return regular
    success = success_replay.sample(success_count, device)
    return {name: torch.cat((regular[name], success[name])) for name in regular}
