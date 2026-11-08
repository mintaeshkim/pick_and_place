import numpy as np
import pytest
import torch

from pick_and_place.fetch import FETCH_STATE_DIM, fetch_policy_state, make_fetch_env
from pick_and_place.fetch.replay import FutureGoalReplayBuffer, GoalEpisode


def test_official_fetch_contract() -> None:
    pytest.importorskip("gymnasium_robotics")
    env = make_fetch_env()
    observation, _ = env.reset(seed=0)

    assert fetch_policy_state(observation).shape == (FETCH_STATE_DIM,)
    assert env.action_space.shape == (4,)
    assert env.spec is not None and env.spec.max_episode_steps == 50
    env.close()


def test_future_goal_replay_relabels_when_sampled() -> None:
    replay = FutureGoalReplayBuffer(2, 1, 1, horizon=1, capacity=2, future_k=4, seed=0)
    replay.future_probability = 1.0
    replay.add_episode(
        GoalEpisode(
            observations=np.array([[0, 1], [2, 3]], np.float32),
            achieved_goals=np.array([[0], [5]], np.float32),
            desired_goal=np.array([9], np.float32),
            actions=np.array([[0.5]], np.float32),
            terminated=np.array([0], np.float32),
        )
    )

    batch = replay.sample(2, torch.device("cpu"))

    np.testing.assert_allclose(batch["state"][:, -1], 5)
    np.testing.assert_allclose(batch["next_state"][:, -1], 5)
    np.testing.assert_allclose(batch["reward"], 0)
