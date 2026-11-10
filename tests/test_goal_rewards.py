from dataclasses import replace

import numpy as np
import pytest
import torch

from agent.replay import FutureGoalReplayBuffer, GoalEpisode
from envs.so101.env import SO101_TASK, SO101GoalEnv
from envs.so101.evaluation import evaluate_goal_policy


def make_env():
    return SO101GoalEnv(
        task=replace(SO101_TASK, success_radius_m=0.025), command_change_weight=0.05
    )


def test_25mm_goal_and_issued_command_cost_include_the_initial_hold_and_gripper():
    env = make_env()
    try:
        observation, _ = env.reset(seed=1)
        initial = env.world.data.ctrl.copy()
        assert env.goal_spec.success_radius == env.task.success_radius_m == 0.025
        assert env.compute_reward([0.025, 0, 0], [0, 0, 0]) == 0
        assert env.compute_reward([0.02501, 0, 0], [0, 0, 0]) == -1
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
    plain = SO101GoalEnv(command_change_weight=0.0)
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


def test_her_preserves_recorded_cost_and_checkpoint_round_trips():
    replay = FutureGoalReplayBuffer(2, 1, 1, 1, 2, success_radius=0.025, seed=3)
    episode = GoalEpisode(
        np.zeros((2, 2), np.float32),
        np.array([[0], [1]], np.float32),
        np.array([5], np.float32),
        np.zeros((1, 1), np.float32),
        np.zeros(1, np.float32),
        np.array([-0.125], np.float32),
    )
    replay.add_episode(episode)
    replay.future_probability = 1
    batch = replay.sample(8, torch.device("cpu"), relabel=False)
    torch.testing.assert_close(batch["reward"], torch.full((8, 1), -1.125))
    batch = replay.sample(8, torch.device("cpu"))
    torch.testing.assert_close(batch["reward"], torch.full((8, 1), -0.125))
    saved = replay.state_dict()
    restored = FutureGoalReplayBuffer(2, 1, 1, 1, 2, success_radius=0.025)
    restored.load_state_dict(saved)
    restored.future_probability = 1
    torch.testing.assert_close(restored.sample(8, torch.device("cpu"))["reward"], batch["reward"])
    legacy = dict(saved)
    del legacy["reward_offsets"]
    restored.load_state_dict(legacy)
    torch.testing.assert_close(restored.sample(8, torch.device("cpu"))["reward"], torch.zeros(8, 1))
    with pytest.raises(ValueError, match="success radius"):
        FutureGoalReplayBuffer(2, 1, 1, 1, 2, success_radius=0.05).load_state_dict(saved)
    with pytest.raises(ValueError, match="finite"):
        replay.add_episode(replace(episode, reward_offsets=np.array([np.nan])))


def test_evaluation_distinguishes_configured_25mm_success_from_50mm_proximity():
    class FixedDistanceEnv(SO101GoalEnv):
        def reset(self, **kwargs):
            obs, info = super().reset(**kwargs)
            self.goal_xyz = self.world.cube_position + [0.03, 0, 0]
            obs["desired_goal"] = self.goal_xyz.astype(np.float32)
            return obs, info

    class HoldingPolicy:
        def action(self, obs):
            return np.array([0, 0, 0, 0, 0, -0.4], np.float32)

    env = FixedDistanceEnv(task=replace(SO101_TASK, success_radius_m=0.025))
    policy = HoldingPolicy()
    policy.spec = replace(env.goal_spec, horizon=1)
    try:
        report = evaluate_goal_policy(policy, env, 1, 0, 1.0)
        assert report["summary"]["success_rate"] == 0
        assert report["summary"]["success_25mm"] == 0
        assert report["summary"]["success_50mm"] == 1
    finally:
        env.close()
