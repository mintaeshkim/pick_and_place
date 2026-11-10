from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from agent.sac import SACAgent, SACConfig
from so101.demos import DemoDataset, ScriptedDemonstrator, add_command_history
from so101.goal_env import SO101_GOAL_SPEC, SO101GoalEnv


def test_scripted_demo_round_trips_through_shared_schema(tmp_path: Path) -> None:
    env = SO101GoalEnv()
    demonstrator = ScriptedDemonstrator(env)
    episode = None
    for seed in range(10):
        episode = demonstrator.collect(seed)
        if episode is not None:
            break
    env.close()

    assert episode is not None
    assert episode.metadata["final_error_m"] <= 0.01
    path = tmp_path / "demos.npz"
    real_episode = replace(episode, metadata={**episode.metadata, "source": "real"})
    DemoDataset((episode, real_episode)).save(path)
    restored = DemoDataset.load(path)

    assert [item.metadata["source"] for item in restored.episodes] == ["sim", "real"]
    np.testing.assert_allclose(restored.episodes[0].actions, episode.actions)
    assert restored.goal_episodes[0].actions.shape == (
        SO101_GOAL_SPEC.horizon,
        SO101_GOAL_SPEC.action_dim,
    )
    assert episode.metadata["action_mode"] == "joint_delta_measured+absolute_gripper"
    legacy = replace(episode, observations=episode.observations[:, :25].copy())
    converted = add_command_history(legacy)
    converted.validate(SO101_GOAL_SPEC)
    np.testing.assert_array_equal(converted.observations, episode.observations)
    for name in ("actions", "achieved_goals", "desired_goal", "rewards", "terminated"):
        np.testing.assert_array_equal(getattr(converted, name), getattr(legacy, name))
    with pytest.raises(ValueError, match="observations must have shape"):
        legacy.validate(SO101_GOAL_SPEC)
    DemoDataset((legacy,)).save(tmp_path / "legacy.npz")
    assert DemoDataset.load(tmp_path / "legacy.npz").episodes[0].observations.shape[-1] == 25
    old_action_episode = replace(episode, actions=episode.actions[:, :4])
    with pytest.raises(ValueError, match="actions must have shape"):
        old_action_episode.validate(SO101_GOAL_SPEC)

    replay_env = SO101GoalEnv()
    replay_env.reset(seed=episode.metadata["seed"])
    for step, action in enumerate(episode.actions):
        observation, _, _, _, _ = replay_env.step(action)
        np.testing.assert_allclose(observation["observation"], episode.observations[step + 1])
    replay_env.close()


def test_behavior_cloning_reduces_demo_action_error() -> None:
    torch.manual_seed(0)
    agent = SACAgent(6, 2, SACConfig(hidden_dims=(32, 32)))
    state = torch.randn(64, 6)
    action = torch.tanh(state[:, :2])
    batch = {"state": state, "action": action}

    with torch.no_grad():
        initial = torch.nn.functional.mse_loss(agent.actor.deterministic(state), action)
    for _ in range(200):
        agent.behavior_clone(batch)
    with torch.no_grad():
        final = torch.nn.functional.mse_loss(agent.actor.deterministic(state), action)

    assert final < initial * 0.2
