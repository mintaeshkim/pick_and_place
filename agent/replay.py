"""Fixed-horizon episode replay with future-goal HER at sample time."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class GoalEpisode:
    observations: NDArray
    achieved_goals: NDArray
    desired_goal: NDArray
    actions: NDArray
    terminated: NDArray
    reward_offsets: NDArray | None = None


class FutureGoalReplayBuffer:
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
        self.achieved_goals = np.empty((self.max_episodes, horizon + 1, goal_dim), dtype=np.float32)
        self.desired_goals = np.empty((self.max_episodes, goal_dim), dtype=np.float32)
        self.actions = np.empty((self.max_episodes, horizon, action_dim), dtype=np.float32)
        self.terminated = np.empty((self.max_episodes, horizon, 1), dtype=np.float32)
        self.reward_offsets = np.empty((self.max_episodes, horizon, 1), dtype=np.float32)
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
        offsets = episode.reward_offsets
        if offsets is not None and (
            np.asarray(offsets).shape != (self.horizon,) or not np.isfinite(offsets).all()
        ):
            raise ValueError("reward offsets must contain one finite value per transition")

        index = self.position
        self.observations[index] = episode.observations
        self.achieved_goals[index] = episode.achieved_goals
        self.desired_goals[index] = episode.desired_goal
        self.actions[index] = episode.actions
        self.terminated[index, :, 0] = episode.terminated
        self.reward_offsets[index, :, 0] = 0 if offsets is None else offsets
        self.position = (index + 1) % self.max_episodes
        self.episodes = min(self.episodes + 1, self.max_episodes)

    def sample(
        self,
        batch_size: int,
        device: torch.device,
        relabel: bool = True,
    ) -> dict[str, torch.Tensor]:
        if self.episodes == 0:
            raise ValueError("cannot sample an empty replay buffer")
        episode = self.rng.integers(self.episodes, size=batch_size)
        timestep = self.rng.integers(self.horizon, size=batch_size)
        goal = self.desired_goals[episode].copy()
        if relabel:
            hindsight = self.rng.random(batch_size) < self.future_probability
            future = self.rng.integers(timestep + 1, self.horizon + 1)
            goal[hindsight] = self.achieved_goals[episode[hindsight], future[hindsight]]

        next_achieved = self.achieved_goals[episode, timestep + 1]
        reward = np.where(
            np.linalg.norm(next_achieved - goal, axis=1) > self.success_radius, -1.0, 0.0
        )
        # Only the goal reward is relabeled; recorded control costs stay with the transition.
        reward += self.reward_offsets[episode, timestep, 0]
        arrays = {
            "state": np.concatenate((self.observations[episode, timestep], goal), axis=1),
            "action": self.actions[episode, timestep],
            "reward": reward[:, None].astype(np.float32),
            "next_state": np.concatenate((self.observations[episode, timestep + 1], goal), axis=1),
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
            "reward_offsets": self.reward_offsets[:count].copy(),
            "position": self.position,
            "episodes": count,
            "rng": self.rng.bit_generator.state,
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        if int(payload["horizon"]) != self.horizon:
            raise ValueError("checkpoint replay horizon does not match")
        if int(payload["max_episodes"]) != self.max_episodes:
            raise ValueError("checkpoint replay capacity does not match")
        if not np.isclose(payload["success_radius"], self.success_radius):
            raise ValueError("checkpoint replay success radius does not match")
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
        offsets = np.asarray(payload.get("reward_offsets", np.zeros_like(self.terminated[:count])))
        if offsets.shape != self.reward_offsets[:count].shape or not np.isfinite(offsets).all():
            raise ValueError("invalid replay reward offsets")
        self.reward_offsets[:count] = offsets
        self.position = int(payload["position"]) % self.max_episodes
        self.episodes = count
        self.rng.bit_generator.state = payload["rng"]
