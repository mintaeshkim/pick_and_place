import gymnasium as gym
import numpy as np

from envs.so101_state.env import SO101GoalEnv
from envs.so101_state.vector import GroupedVectorEnv


def test_grouped_state_workers_preserve_batch_order_and_partial_resets():
    grouped = GroupedVectorEnv(SO101GoalEnv, 4, 2)
    serial = gym.vector.SyncVectorEnv([SO101GoalEnv] * 4, autoreset_mode="Disabled")

    def compare(actual, expected):
        for key in expected:
            if not key.startswith("_"):
                np.testing.assert_array_equal(actual[key], expected[key])

    try:
        compare(grouped.reset(seed=13)[0], serial.reset(seed=13)[0])
        actions = np.arange(24, dtype=np.float32).reshape(4, 6) / 24
        actual, expected = grouped.step(actions), serial.step(actions)
        compare(actual[0], expected[0])
        for values, reference in zip(actual[1:4], expected[1:4], strict=True):
            np.testing.assert_array_equal(values, reference)
        compare(actual[4], expected[4])
        seeds = [None, 101, None, None]
        mask = np.array([False, True, False, False])
        compare(
            grouped.reset(seed=seeds, options={"reset_mask": mask})[0],
            serial.reset(seed=seeds, options={"reset_mask": mask})[0],
        )
        compare(grouped.step(actions)[0], serial.step(actions)[0])
    finally:
        grouped.close()
        serial.close()
