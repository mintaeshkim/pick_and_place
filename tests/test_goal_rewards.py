import numpy as np
import pytest

from config import TaskConfig
from task.env import FrameEnv


def make_env():
    return FrameEnv(task=TaskConfig(), command_change_weight=0.05)


def test_placement_reward_and_issued_command_cost_include_the_initial_hold_and_gripper():
    env = make_env()
    try:
        observation, _ = env.reset(seed=1)
        initial = env.world.data.ctrl.copy()
        assert env.compute_reward(None, None, {"is_success": True}) == 0
        assert env.compute_reward(None, None, {"is_success": False}) == -1
        # The initial gripper holding target is 30/100; preserve it while moving one arm target.
        observation, reward, _, _, info = env.step(np.array([1, 0, 0, 0, 0, -0.4]))
        step_deg = env.control_config.max_acceleration_deg_s2[0] / env.task.fps**2
        expected_cost = 0.05 * (step_deg / env.command_change_scale[0]) ** 2
        assert info["command_change_cost"] == pytest.approx(expected_cost)
        assert reward == pytest.approx(info["goal_reward"] - expected_cost)
        assert info["reward_offset"] == -info["command_change_cost"]
        # Costs apply to issued targets even while the actuator still holds its delayed target.
        np.testing.assert_array_equal(env.world.data.ctrl, initial)
        state = observation["observation"].copy()
        state[25:31] = state[31:37]
        state[9:14] += 20  # Measured tracking error is not a target-change penalty.
        assert env.command_change_cost(state) == 0
        state[30] += 50  # Half of the gripper's opening range is one normalized unit.
        assert env.command_change_cost(state) == pytest.approx(0.05)
        np.testing.assert_allclose(env.command_change_cost(np.stack([state, state])), [0.05, 0.05])
        reset, _ = env.reset(seed=1)
        assert env.command_change_cost(reset["observation"]) == 0
    finally:
        env.close()


def test_command_cost_does_not_change_physics_or_goal_observations():
    plain = FrameEnv(task=TaskConfig(), command_change_weight=0.0)
    smooth = make_env()
    try:
        plain.reset(seed=11)
        smooth.reset(seed=11)
        for action in np.random.default_rng(7).uniform(-1, 1, (30, 6)).astype(np.float32):
            a, ra, ta, xa, ia = plain.step(action)
            b, rb, tb, xb, ib = smooth.step(action)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])
            assert (ta, xa, ia["is_success"]) == (tb, xb, ib["is_success"])
            assert rb == pytest.approx(ra - ib["command_change_cost"])
    finally:
        plain.close()
        smooth.close()
