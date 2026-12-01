"""Physical outcome, action deadline, and replay are three distinct contracts."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from config import CONTROLLED_PLACEMENT, GOAL_DISCOUNT, LEGACY_PLACEMENT, RLPDConfig
from rl.loop import _Rollout
from rl.replay import ReplayBuffer
from rl.rlpd import RLPDAgent
from task.env import SO101_TASK, FrameEnv, VisualFrameEnv


@pytest.fixture
def env():
    with FrameEnv(task=replace(SO101_TASK, placement_rule=CONTROLLED_PLACEMENT)) as env:
        env.reset(seed=7)
        yield env


def sample(j, tick, *, grip=False, floor=True, inside=True, bottom=0.010, x=0.0, speed=0.010):
    assert not j.done
    j.tick = tick
    j.observe(grip, floor, inside, bottom, np.array([x, 0.0]), speed)


def test_first_release_and_first_touchdown(env):
    j = env.controlled
    sample(j, 120, floor=False)
    sample(j, 122, x=0.003)
    assert j.release_tick == 120 and j.landing_tick == 122
    sample(j, 131, grip=True)  # Contact interrupts the hold, not a second release.
    sample(j, 132)
    sample(j, 231)
    assert not j.done
    sample(j, 232)
    assert j.confirm_tick == 232


@pytest.mark.parametrize(
    "at_release,at_landing,reason",
    [
        ({"inside": False}, {}, "release_outside"),
        ({"bottom": 0.010001}, {}, "release_above_10mm"),
        ({}, {"x": 0.003001}, "release_to_landing_over_3mm"),
        ({}, {"inside": False}, "first_landing_outside"),
    ],
)
def test_invalid_first_drop_is_terminal(env, at_release, at_landing, reason):
    j = env.controlled
    sample(j, 300, floor=False, **at_release)
    if not j.done:
        sample(j, 303, **at_landing)
    assert j.done and not j.confirm_tick and j.failure == reason
    with pytest.raises(RuntimeError, match="reset"):
        env.step(np.zeros(6))


def test_deadline_is_inclusive_but_tail_cannot_start_a_new_hold(env):
    j = env.controlled
    sample(j, 1999, floor=False)
    sample(j, 2000)
    sample(j, 2099)
    assert not j.done
    sample(j, 2100)
    assert j.confirm_tick == 2100
    env.reset(seed=7)
    j = env.controlled
    sample(j, 2000)
    sample(j, 2001, speed=0.010001)
    assert j.timeout == "no_stable_0.5s" and not j.failure
    env.reset(seed=7)
    j = env.controlled
    sample(j, 2000, floor=False)
    assert j.timeout == "no_table_landing_by_10s" and not j.failure
    env.reset(seed=7)
    j = env.controlled
    sample(j, 2000, grip=True, floor=False)
    assert j.timeout == "no_release_by_10s" and not j.failure


@pytest.mark.parametrize("historical_terminal", [False, True])
def test_timeout_still_allows_action_250_then_requires_reset(env, historical_terminal):
    env.timeout_terminal = historical_terminal
    for i in range(250):
        _, r, done, trunc, info = env.step(np.zeros(6))
        assert done == (i == 249 and historical_terminal)
        assert trunc == (i == 249 and not historical_terminal)
    assert not info["is_success"] and info["placement_failure"] == "no_lift"
    assert r == -1 and info["failure_tail_cost"] == 0 and info["physics_elapsed_s"] == 10
    with pytest.raises(RuntimeError, match="reset"):
        env.step(np.zeros(6))


@pytest.mark.parametrize("step", [125, 250])
def test_bad_release_is_terminal_even_on_last_action(env, monkeypatch, step):
    judge = env.controlled
    env.steps = step - 1
    judge.tick = judge.lift_tick = 8 * env.steps

    def bad_release(world):
        judge.tick += 1
        judge.observe(judge.tick < 8 * step, False, True, 0.01001, np.zeros(2), 0)
        return judge.done

    monkeypatch.setattr(judge, "_sample", bad_release)
    _, _, terminated, truncated, info = env.step(np.zeros(6))
    assert terminated and not truncated and info["placement_failure"] == "release_above_10mm"
    assert info["goal_reward"] == pytest.approx(-sum(GOAL_DISCOUNT**i for i in range(251 - step)))


def test_interrupted_grace_bootstraps_from_last_real_rgb_and_state(monkeypatch):
    kwargs = {"goal_mask": True, "visual_dr": True}
    with (
        VisualFrameEnv(
            task=replace(SO101_TASK, placement_rule=CONTROLLED_PLACEMENT), **kwargs
        ) as env,
        VisualFrameEnv(
            task=replace(SO101_TASK, placement_rule=LEGACY_PLACEMENT), **kwargs
        ) as reference,
    ):
        # Same moving arm and 40-ms queue in both worlds. Only the placement sensors
        # on the last decision are synthetic; all states and both RGB views are real renders.
        action = np.full(6, 0.6, dtype=np.float32)
        env.reset(seed=17)
        reference.reset(seed=17)
        for _ in range(4):
            before = env.step(action)[0]
            reference.step(action)
        env.steps = reference.steps = 249
        judge = env.controlled
        judge.tick = judge.lift_tick = 1992

        def interrupted_hold(world):
            judge.tick += 1
            grip = judge.tick < 2000 or judge.tick == 2040
            judge.observe(grip, judge.tick >= 2000, True, 0.005, np.zeros(2), 0.001)
            return judge.done

        monkeypatch.setattr(judge, "_sample", interrupted_hold)
        expected, *_ = reference.step(action)  # exactly at the action boundary; no verification
        got, reward, terminated, truncated, info = env.step(action)
        assert truncated and not terminated and not info["is_success"]
        assert info["placement_failure"] == "no_stable_0.5s" and info["failure_tail_cost"] == 0
        assert info["elapsed_s"] == 10 and info["physics_elapsed_s"] == pytest.approx(10.2)
        assert not np.allclose(env.world.joint_state(), reference.world.joint_state())
        for key in ("observation", "achieved_goal", "desired_goal"):
            np.testing.assert_array_equal(got[key], expected[key])
        for key in expected["actor"]:
            np.testing.assert_array_equal(got["actor"][key], expected["actor"][key])
        rollout = _Rollout(0, before)
        rollout.append(got, action, reward, terminated, info)
        shapes = {k: (v.shape, v.dtype) for k, v in got["actor"].items()}
        spec = env.goal_spec
    for storage in (None, "cpu"):
        replay = ReplayBuffer(
            spec.observation_dim, 3, 6, 1, 1, actor_shapes=shapes, storage_device=storage
        )
        replay.add_episode(rollout.episode())
        batch = replay.sample(1, torch.device("cpu"))
        assert batch["terminated"].item() == 0
        np.testing.assert_array_equal(
            batch["next_state"][0], np.r_[expected["observation"], expected["desired_goal"]]
        )
        for key in shapes:
            np.testing.assert_array_equal(batch["next_" + key][0], expected["actor"][key])


def test_critic_continues_at_timeout_but_not_after_a_terminal():
    agent = RLPDAgent(4, 1, RLPDConfig(hidden_dims=(8,), num_critics=2))
    with torch.no_grad():
        for parameter in agent.target_critic.parameters():
            parameter.zero_()
        agent.target_critic.layers[-1].bias.fill_(-10)
        agent.log_alpha.fill_(-1000)
    batch = {
        "next_state": torch.zeros(2, 4),
        "reward": -torch.ones(2, 1),
        "terminated": torch.tensor([[0.0], [1.0]]),
    }
    target, _ = agent._critic_target(batch)
    torch.testing.assert_close(target.flatten(), torch.tensor([-1.0 - GOAL_DISCOUNT * 10, -1.0]))


def test_no_incentive_to_end_in_failure_early(env):
    for step in (1, 70, 249, 250):
        remaining = 250 - step
        tail = env.controlled.failure_tail(remaining)
        reward = env.compute_reward(None, None, {"is_success": False, "failure_tail_cost": tail})
        assert reward == pytest.approx(-sum(GOAL_DISCOUNT**i for i in range(remaining + 1)))


def test_last_decision_owns_passive_confirmation_without_repeating_delta(env, monkeypatch):
    obs, _ = env.reset(seed=7)
    rollout = _Rollout(0, obs)
    action = np.zeros(6, np.float32)
    for _ in range(249):
        obs, reward, done, _, info = env.step(action)
        rollout.append(obs, action, reward, done, info)
    judge = env.controlled
    judge.lift_tick = judge.tick

    def sample_at_deadline(w):
        judge.tick += 1
        contact = judge.tick < judge.deadline
        judge.observe(contact, not contact, True, 0.01, np.zeros(2), 0.01)
        return judge.done

    monkeypatch.setattr(judge, "_sample", sample_at_deadline)
    calls = []
    original = env.world.apply

    def apply(command, **kwargs):
        calls.append(command)
        original(command, **kwargs)

    monkeypatch.setattr(env.world, "apply", apply)
    action = np.full(6, 0.5, np.float32)
    obs, reward, done, trunc, info = env.step(action)
    rollout.append(obs, action, reward, done, info)
    ep = rollout.episode()
    assert done and not trunc and info["is_success"] and info["goal_reward"] == 0
    assert info["physics_elapsed_s"] == 10.5 and info["elapsed_s"] == 10.0
    assert len(calls) == 14 and all(command is calls[0] for command in calls)
    assert env.steps == len(ep.actions) == 250 and ep.terminated.sum() == 1
    assert ep.rewards[-1] == np.float32(-info["command_change_cost"])


@pytest.mark.parametrize("device_replay", [False, True])
def test_terminal_failure_preserves_real_reward_even_across_checkpoint(device_replay):
    obs = {"observation": np.zeros(2), "achieved_goal": np.zeros(1), "desired_goal": np.ones(1)}
    shapes = {}
    if device_replay:
        obs["actor"] = {"goal_mask": np.ones((1, 2, 2), dtype=np.uint8)}
        shapes = {"goal_mask": ((1, 2, 2), np.uint8)}
    rollout = _Rollout(0, obs)
    rollout.append(obs, np.array([0.0]), -34.25, True, {"is_success": False, "reward_offset": -0.1})

    def buffer():
        return ReplayBuffer(
            2, 1, 1, 2, 4, actor_shapes=shapes, storage_device="cpu" if device_replay else None
        )

    replay = buffer()
    replay.add_episode(rollout.episode())
    restored = buffer()
    restored.load_state_dict(replay.state_dict())
    for b in (replay, restored):
        batch = b.sample(1, torch.device("cpu"))
        assert batch["reward"].item() == -34.25 and batch["terminated"].item() == 1
