"""Episode replay with optional future-goal HER at sample time."""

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
    actor_observations: dict[str, NDArray] | None = None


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
        terminal_success: bool = False,
        *,
        actor_shapes: dict[str, tuple[tuple[int, ...], np.dtype]] | None = None,
        storage_device: torch.device | str | None = None,
    ):
        if min(observation_dim, goal_dim, action_dim, horizon) < 1 or capacity < horizon:
            raise ValueError("replay dimensions and capacity must be positive")
        if future_k < 0 or success_radius <= 0:
            raise ValueError("future_k and success radius are invalid")
        if terminal_success and future_k:
            raise ValueError("physical placement goals cannot be relabeled")

        self.horizon = horizon
        self.max_episodes = capacity // horizon
        self.future_probability = 1.0 - 1.0 / (future_k + 1.0)
        self.success_radius = success_radius
        self.terminal_success = terminal_success
        self.observations = np.zeros(
            (self.max_episodes, horizon + 1, observation_dim), dtype=np.float32
        )
        self.achieved_goals = np.zeros((self.max_episodes, horizon + 1, goal_dim), dtype=np.float32)
        self.desired_goals = np.empty((self.max_episodes, goal_dim), dtype=np.float32)
        self.actions = np.zeros((self.max_episodes, horizon, action_dim), dtype=np.float32)
        self.terminated = np.zeros((self.max_episodes, horizon, 1), dtype=np.float32)
        self.reward_offsets = np.zeros((self.max_episodes, horizon, 1), dtype=np.float32)
        self.actor_shapes = actor_shapes or {}
        self.actor_observations: list[dict[str, NDArray]] = []
        # Visual placement has a fixed physical goal. Store all learner inputs once,
        # including the final observation, and gather current/next rows on the device.
        self.device_columns: dict[str, torch.Tensor] = {}
        if storage_device is not None:
            if not self.actor_shapes or not terminal_success:
                raise ValueError("device storage requires visual placement observations")
            shapes = {
                **self.actor_shapes,
                "state": ((observation_dim + goal_dim,), np.float32),
                "action": ((action_dim,), np.float32),
                "reward": ((1,), np.float32),
                "terminated": ((1,), np.float32),
            }
            slots = self.max_episodes * (horizon + 1)
            self.device_columns = {
                name: torch.empty(
                    (slots, *shape),
                    dtype=torch.from_numpy(np.empty(0, dtype)).dtype,
                    device=storage_device,
                )
                for name, (shape, dtype) in shapes.items()
            }
        self.lengths = np.zeros(self.max_episodes, dtype=np.int32)
        self.episode_ends = np.empty(0, dtype=np.int64)
        self.position = self.episodes = 0
        self.rng = np.random.default_rng(seed)

    @property
    def size(self) -> int:
        return int(self.episode_ends[-1]) if self.episodes else 0

    def _check_actor_observations(self, observations: dict[str, NDArray], steps: int) -> None:
        if observations.keys() != self.actor_shapes.keys():
            raise ValueError("episode actor observation keys do not match the replay")
        for name, (shape, dtype) in self.actor_shapes.items():
            values = observations[name]
            if values.shape != (steps + 1, *shape) or values.dtype != dtype:
                raise ValueError(f"invalid actor observation array for {name}")

    def _store_frames(self, index: int, steps: int, actor: dict[str, NDArray]) -> None:
        if self.device_columns:
            goal = np.broadcast_to(
                self.desired_goals[index], (steps + 1, self.desired_goals.shape[1])
            )
            terminated = self.terminated[index, :steps]
            values = {
                **actor,
                "state": np.concatenate((self.observations[index, : steps + 1], goal), axis=1),
                "action": self.actions[index, :steps],
                "terminated": terminated,
                "reward": terminated - 1 + self.reward_offsets[index, :steps],
            }
            start = index * (self.horizon + 1)
            for name, array in values.items():
                # Demo images may be read-only memory maps.
                if not (array.flags.writeable and array.flags.c_contiguous):
                    array = array.copy()
                source = torch.from_numpy(array)
                self.device_columns[name][start : start + len(array)].copy_(source)
        elif index == len(self.actor_observations):
            self.actor_observations.append(actor)
        else:
            self.actor_observations[index] = actor

    def add_episode(self, episode: GoalEpisode) -> None:
        steps = len(episode.actions)
        if not 1 <= steps <= self.horizon:
            raise ValueError("episode length must be between one step and the horizon")
        expected = {
            "observations": (steps + 1, self.observations.shape[-1]),
            "achieved_goals": (steps + 1, self.achieved_goals.shape[-1]),
            "desired_goal": self.desired_goals.shape[1:],
            "actions": (steps, self.actions.shape[-1]),
            "terminated": (steps,),
        }
        for name, shape in expected.items():
            if np.asarray(getattr(episode, name)).shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
        if self.terminal_success and (
            np.any(episode.terminated[:-1]) or episode.terminated[-1] not in (0, 1)
        ):
            raise ValueError("placement may only terminate at the last step")
        offsets = episode.reward_offsets
        if offsets is not None and (
            np.asarray(offsets).shape != (steps,) or not np.isfinite(offsets).all()
        ):
            raise ValueError("reward offsets must contain one finite value per transition")
        actor_observations = episode.actor_observations or {}
        self._check_actor_observations(actor_observations, steps)

        index = self.position
        previous_steps = self.lengths[index]
        self.observations[index, : steps + 1] = episode.observations
        self.achieved_goals[index, : steps + 1] = episode.achieved_goals
        self.desired_goals[index] = episode.desired_goal
        self.actions[index, :steps] = episode.actions
        self.terminated[index, :steps, 0] = episode.terminated
        self.reward_offsets[index, :steps, 0] = 0 if offsets is None else offsets
        self.observations[index, steps + 1 : previous_steps + 1] = 0
        self.achieved_goals[index, steps + 1 : previous_steps + 1] = 0
        self.actions[index, steps:previous_steps] = 0
        self.terminated[index, steps:previous_steps] = 0
        self.reward_offsets[index, steps:previous_steps] = 0
        if self.actor_shapes:
            self._store_frames(index, steps, actor_observations)
        self.lengths[index] = steps
        self.position = (index + 1) % self.max_episodes
        self.episodes = min(self.episodes + 1, self.max_episodes)
        self.episode_ends = np.cumsum(self.lengths[: self.episodes])

    def sample(
        self,
        batch_size: int,
        device: torch.device,
        relabel: bool = True,
    ) -> dict[str, torch.Tensor]:
        if self.episodes == 0:
            raise ValueError("cannot sample an empty replay buffer")
        full_length = self.size == self.episodes * self.horizon
        if full_length:
            episode = self.rng.integers(self.episodes, size=batch_size)
            timestep = self.rng.integers(self.horizon, size=batch_size)
        else:
            transition = self.rng.integers(self.size, size=batch_size)
            episode = np.searchsorted(self.episode_ends, transition, side="right")
            timestep = transition - (self.episode_ends[episode] - self.lengths[episode])
        if self.device_columns:
            # The seeded sampler and its checkpoint stay identical to host replay.
            # Only these indices cross the bus on a learner update.
            indices = torch.as_tensor(
                episode * (self.horizon + 1) + timestep, device=self.device_columns["state"].device
            )
            following = indices + 1
            batch = {
                key: value.index_select(0, indices) for key, value in self.device_columns.items()
            }
            for key in ("state", *self.actor_shapes):
                batch["next_" + key] = self.device_columns[key].index_select(0, following)
            return {key: value.to(device) for key, value in batch.items()}
        goal = self.desired_goals[episode].copy()
        if relabel and not self.terminal_success:
            hindsight = self.rng.random(batch_size) < self.future_probability
            end = self.horizon if full_length else self.lengths[episode]
            future = self.rng.integers(timestep + 1, end + 1)
            goal[hindsight] = self.achieved_goals[episode[hindsight], future[hindsight]]

        terminated = self.terminated[episode, timestep]
        if self.terminal_success:
            reward = terminated[:, 0] - 1.0
        else:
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
            "terminated": terminated,
        }
        for name in self.actor_shapes:
            column = [observations[name] for observations in self.actor_observations]
            arrays[name] = np.stack([column[i][t] for i, t in zip(episode, timestep, strict=True)])
            arrays["next_" + name] = np.stack(
                [column[i][t + 1] for i, t in zip(episode, timestep, strict=True)]
            )
        return {name: torch.as_tensor(value, device=device) for name, value in arrays.items()}

    def state_dict(self) -> dict[str, Any]:
        count = self.episodes
        payload = {
            "horizon": self.horizon,
            "max_episodes": self.max_episodes,
            "future_probability": self.future_probability,
            "success_radius": self.success_radius,
            "terminal_success": self.terminal_success,
            "lengths": self.lengths[:count].copy(),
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
        if self.device_columns:
            # Save only valid frames on CPU in the original, portable checkpoint format.
            payload["actor_observations"] = [
                {
                    key: self.device_columns[key]
                    .narrow(0, index * (self.horizon + 1), int(steps) + 1)
                    .to("cpu", copy=True)
                    for key in self.actor_shapes
                }
                for index, steps in enumerate(payload["lengths"])
            ]
        elif self.actor_shapes:
            # Tensor storage keeps large uint8 arrays out of the pickle metadata.
            payload["actor_observations"] = [
                {name: torch.from_numpy(values) for name, values in observations.items()}
                for observations in self.actor_observations
            ]
        return payload

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        if int(payload["horizon"]) != self.horizon:
            raise ValueError("checkpoint replay horizon does not match")
        if int(payload["max_episodes"]) != self.max_episodes:
            raise ValueError("checkpoint replay capacity does not match")
        if not np.isclose(payload["success_radius"], self.success_radius):
            raise ValueError("checkpoint replay success radius does not match")
        if payload.get("terminal_success", False) != self.terminal_success:
            raise ValueError("checkpoint replay success condition does not match")
        count = int(payload["episodes"])
        if not 0 <= count <= self.max_episodes:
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
        lengths = np.asarray(payload.get("lengths", np.full(count, self.horizon)))
        if lengths.shape != (count,) or np.any((lengths < 1) | (lengths > self.horizon)):
            raise ValueError("invalid replay episode lengths")
        saved_actor = payload.get("actor_observations")
        if (saved_actor is not None) != bool(self.actor_shapes):
            raise ValueError("checkpoint actor observations do not match the replay")
        if saved_actor is not None:
            if len(saved_actor) != count:
                raise ValueError("invalid replay actor episode count")
            self.actor_observations.clear()
            for index, (values, steps) in enumerate(zip(saved_actor, lengths, strict=True)):
                arrays = {name: value.cpu().numpy() for name, value in values.items()}
                self._check_actor_observations(arrays, int(steps))
                self._store_frames(index, int(steps), arrays)
        self.lengths[:count] = lengths
        self.episode_ends = np.cumsum(self.lengths[:count])
        self.position = int(payload["position"]) % self.max_episodes
        self.episodes = count
        self.rng.bit_generator.state = payload["rng"]
