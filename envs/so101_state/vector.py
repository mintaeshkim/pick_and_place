"""Step groups of state environments in a bounded number of processes."""

from functools import partial

import numpy as np
from gymnasium.vector import AsyncVectorEnv, AutoresetMode, SyncVectorEnv, VectorEnv
from gymnasium.vector.utils import batch_space


def _info_values(info):
    return {key: value for key, value in info.items() if not key.startswith("_")}


class _EnvGroup(SyncVectorEnv):
    def __init__(self, make_env, size: int, index: int):
        super().__init__([make_env] * size, copy=False, autoreset_mode=AutoresetMode.DISABLED)
        self.index = index

    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        masks = options.pop("lane_reset_masks", None)
        if masks is not None:
            options["reset_mask"] = masks[self.index]
        observation, info = super().reset(seed=seed, options=options)
        return observation, _info_values(info)

    def step(self, actions):
        observation, rewards, terminated, truncated, info = super().step(actions)
        return observation, rewards, terminated, truncated, _info_values(info)


class GroupedVectorEnv(VectorEnv):
    """Expose a flat batch while each process steps several independent MuJoCo worlds."""

    def __init__(self, make_env, num_envs: int, num_workers: int):
        self.closed = True
        if not 1 <= num_workers <= num_envs or num_envs % num_workers:
            raise ValueError("num_workers must divide num_envs")
        self.num_envs = num_envs
        self.group_size = num_envs // num_workers
        self.autoreset_mode = AutoresetMode.DISABLED
        with make_env() as example:
            self.single_observation_space = example.observation_space
            self.single_action_space = example.action_space
            self.metadata = {**example.metadata, "autoreset_mode": self.autoreset_mode}
        self.observation_space = batch_space(self.single_observation_space, num_envs)
        self.action_space = batch_space(self.single_action_space, num_envs)
        self.pool = AsyncVectorEnv(
            [partial(_EnvGroup, make_env, self.group_size, index) for index in range(num_workers)],
            context="spawn",
            autoreset_mode=self.autoreset_mode,
            copy=False,
        )
        self.closed = False

    def _flatten(self, values):
        return {
            key: value.reshape(self.num_envs, *value.shape[2:])
            for key, value in _info_values(values).items()
        }

    def reset(self, *, seed=None, options=None):
        if isinstance(seed, int):
            seed = list(range(seed, seed + self.num_envs))
        if seed is not None:
            if len(seed) != self.num_envs:
                raise ValueError("expected one seed per environment")
            seed = [
                seed[start : start + self.group_size]
                for start in range(0, self.num_envs, self.group_size)
            ]
        options = dict(options or {})
        mask = options.get("reset_mask")
        if mask is not None:
            if mask.shape != (self.num_envs,) or mask.dtype != np.bool_:
                raise ValueError("expected one boolean reset flag per environment")
            masks = mask.reshape(-1, self.group_size)
            options.update(lane_reset_masks=masks, reset_mask=masks.any(axis=1))
        observation, info = self.pool.reset(seed=seed, options=options)
        return self._flatten(observation), self._flatten(info)

    def step(self, actions):
        grouped = actions.reshape(-1, self.group_size, *self.single_action_space.shape)
        observation, rewards, terminated, truncated, info = self.pool.step(grouped)
        return (
            self._flatten(observation),
            rewards.ravel(),
            terminated.ravel(),
            truncated.ravel(),
            self._flatten(info),
        )

    def close_extras(self, **kwargs):
        self.pool.close(**kwargs)
