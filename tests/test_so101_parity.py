import numpy as np

from fetch import FETCH_SPEC
from so101.fetch_parity import (
    ACTION_SCALE_M,
    SO101_PARITY_SPEC,
    SO101FetchParityEnv,
)


def test_so101_matches_fetch_learning_contract() -> None:
    assert SO101_PARITY_SPEC == FETCH_SPEC
    env = SO101FetchParityEnv()
    observation, info = env.reset(seed=0)

    assert set(observation) == {"observation", "achieved_goal", "desired_goal"}
    assert observation["observation"].shape == (25,)
    assert observation["achieved_goal"].shape == (3,)
    assert observation["desired_goal"].shape == (3,)
    assert env.action_space.shape == (4,)
    np.testing.assert_allclose(observation["achieved_goal"], info["cube_position_true_m"])
    np.testing.assert_allclose(
        observation["observation"][6:9],
        observation["achieved_goal"] - observation["observation"][:3],
        atol=1e-7,
    )
    env.close()


def test_so101_parity_reset_and_horizon_are_deterministic() -> None:
    env = SO101FetchParityEnv()
    first, _ = env.reset(seed=7)
    second, _ = env.reset(seed=7)
    for key in first:
        np.testing.assert_allclose(first[key], second[key])

    for step in range(SO101_PARITY_SPEC.horizon):
        _, _, terminated, truncated, _ = env.step(np.zeros(4, np.float32))
        assert not terminated
        assert truncated == (step == SO101_PARITY_SPEC.horizon - 1)
    env.close()


def test_so101_parity_action_and_sparse_reward_match_fetch() -> None:
    env = SO101FetchParityEnv()
    env.reset(seed=1)
    action = np.array([0.2, -0.4, 0.6, -1.0], np.float32)
    observation, reward, _, _, info = env.step(action)

    np.testing.assert_allclose(info["raw_action"][:3], action[:3] * ACTION_SCALE_M)
    assert info["raw_action"][3] == 0.0
    expected = env.compute_reward(observation["achieved_goal"], observation["desired_goal"])
    assert reward == expected
    np.testing.assert_array_equal(
        env.compute_reward(
            np.array([[0, 0, 0], [0, 0, 0]], np.float32),
            np.array([[0.04, 0, 0], [0.06, 0, 0]], np.float32),
        ),
        np.array([0, -1], np.float32),
    )
    env.close()
