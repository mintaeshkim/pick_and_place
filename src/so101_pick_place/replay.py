"""Compact replay and future-goal hindsight relabeling."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from so101_pick_place.history import HistoryEncoder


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


@dataclass(frozen=True, slots=True)
class GoalEpisode:
    observations: NDArray
    achieved_goals: NDArray
    desired_goal: NDArray
    actions: NDArray
    terminated: NDArray


class FutureGoalReplayBuffer:
    """Fixed-horizon episode replay with future HER applied when sampling."""

    def __init__(
        self,
        observation_dim: int,
        goal_dim: int,
        action_dim: int,
        horizon: int,
        capacity: int,
        future_k: int = 4,
        success_radius: float = 0.05,
        seed: int = 0,
    ):
        if min(observation_dim, goal_dim, action_dim, horizon) < 1 or capacity < horizon:
            raise ValueError("replay dimensions and capacity must be positive")
        if future_k < 0 or success_radius <= 0:
            raise ValueError("future_k and success radius are invalid")

        self.horizon = horizon
        self.max_episodes = capacity // horizon
        self.future_probability = 1.0 - 1.0 / (future_k + 1.0)
        self.success_radius = success_radius
        self.observations = np.empty(
            (self.max_episodes, horizon + 1, observation_dim), dtype=np.float32
        )
        self.achieved_goals = np.empty(
            (self.max_episodes, horizon + 1, goal_dim), dtype=np.float32
        )
        self.desired_goals = np.empty((self.max_episodes, goal_dim), dtype=np.float32)
        self.actions = np.empty((self.max_episodes, horizon, action_dim), dtype=np.float32)
        self.terminated = np.empty((self.max_episodes, horizon, 1), dtype=np.float32)
        self.position = self.episodes = 0
        self.rng = np.random.default_rng(seed)

    @property
    def size(self) -> int:
        return self.episodes * self.horizon

    def add_episode(self, episode: GoalEpisode) -> None:
        expected = {
            "observations": self.observations.shape[1:],
            "achieved_goals": self.achieved_goals.shape[1:],
            "desired_goal": self.desired_goals.shape[1:],
            "actions": self.actions.shape[1:],
            "terminated": (self.horizon,),
        }
        for name, shape in expected.items():
            if np.asarray(getattr(episode, name)).shape != shape:
                raise ValueError(f"{name} must have shape {shape}")

        index = self.position
        self.observations[index] = episode.observations
        self.achieved_goals[index] = episode.achieved_goals
        self.desired_goals[index] = episode.desired_goal
        self.actions[index] = episode.actions
        self.terminated[index, :, 0] = episode.terminated
        self.position = (index + 1) % self.max_episodes
        self.episodes = min(self.episodes + 1, self.max_episodes)

    def sample(self, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
        if self.episodes == 0:
            raise ValueError("cannot sample an empty replay buffer")
        episode = self.rng.integers(self.episodes, size=batch_size)
        timestep = self.rng.integers(self.horizon, size=batch_size)
        goal = self.desired_goals[episode].copy()
        hindsight = self.rng.random(batch_size) < self.future_probability
        future = self.rng.integers(timestep + 1, self.horizon + 1)
        goal[hindsight] = self.achieved_goals[episode[hindsight], future[hindsight]]

        next_achieved = self.achieved_goals[episode, timestep + 1]
        reward = np.where(
            np.linalg.norm(next_achieved - goal, axis=1) > self.success_radius, -1.0, 0.0
        )
        arrays = {
            "state": np.concatenate((self.observations[episode, timestep], goal), axis=1),
            "action": self.actions[episode, timestep],
            "reward": reward[:, None].astype(np.float32),
            "next_state": np.concatenate(
                (self.observations[episode, timestep + 1], goal), axis=1
            ),
            "terminated": self.terminated[episode, timestep],
        }
        return {name: torch.as_tensor(value, device=device) for name, value in arrays.items()}

    def state_dict(self) -> dict[str, Any]:
        count = self.episodes
        return {
            "horizon": self.horizon,
            "max_episodes": self.max_episodes,
            "future_probability": self.future_probability,
            "success_radius": self.success_radius,
            "observations": self.observations[:count].copy(),
            "achieved_goals": self.achieved_goals[:count].copy(),
            "desired_goals": self.desired_goals[:count].copy(),
            "actions": self.actions[:count].copy(),
            "terminated": self.terminated[:count].copy(),
            "position": self.position,
            "episodes": count,
            "rng": self.rng.bit_generator.state,
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        if int(payload["horizon"]) != self.horizon:
            raise ValueError("checkpoint replay horizon does not match")
        if int(payload["max_episodes"]) != self.max_episodes:
            raise ValueError("checkpoint replay capacity does not match")
        count = int(payload["episodes"])
        if count > self.max_episodes:
            raise ValueError("checkpoint replay is larger than the buffer")
        for name in (
            "observations",
            "achieved_goals",
            "desired_goals",
            "actions",
            "terminated",
        ):
            source = np.asarray(payload[name])
            target = getattr(self, name)[:count]
            if source.shape != target.shape:
                raise ValueError(f"invalid replay array shape for {name}: {source.shape}")
            target[:] = source
        self.position = int(payload["position"]) % self.max_episodes
        self.episodes = count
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
