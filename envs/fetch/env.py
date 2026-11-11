"""Thin adapter around the official FetchPickAndPlace-v4 environment."""

from typing import Any

import gymnasium as gym
from numpy.typing import NDArray

from agent.goal import GoalSpec, goal_policy_state

FETCH_SPEC = GoalSpec()
FETCH_OBSERVATION_DIM = FETCH_SPEC.observation_dim
FETCH_GOAL_DIM = FETCH_SPEC.goal_dim
FETCH_STATE_DIM = FETCH_SPEC.state_dim
FETCH_ACTION_DIM = FETCH_SPEC.action_dim
FETCH_HORIZON = FETCH_SPEC.horizon
FETCH_SUCCESS_RADIUS_M = FETCH_SPEC.success_radius


def make_fetch_env() -> gym.Env:
    try:
        import gymnasium_robotics
    except ImportError as error:
        raise ImportError("install Fetch support with: pip install -e '.[train]'") from error

    gym.register_envs(gymnasium_robotics)
    return gym.make("FetchPickAndPlace-v4", max_episode_steps=FETCH_HORIZON)


def fetch_policy_state(observation: dict[str, Any]) -> NDArray:
    return goal_policy_state(observation, FETCH_SPEC)
