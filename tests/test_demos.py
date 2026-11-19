from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from envs.so101_state.demos import DemoDataset, ScriptedDemonstrator
from envs.so101_state.env import SO101_CONTROL, SO101_GOAL_SPEC, SO101GoalEnv


@pytest.mark.parametrize("gripper_delay_s", (0.04, 0.08))
def test_scripted_demo_round_trips_through_shared_schema(
    tmp_path: Path, gripper_delay_s: float
) -> None:
    control = replace(SO101_CONTROL, gripper_command_latency_s=gripper_delay_s)
    env = SO101GoalEnv(control=control)
    demonstrator = ScriptedDemonstrator(env)
    episode = None
    for seed in range(10):
        episode = demonstrator.collect(seed)
        if episode is not None:
            break
    env.close()

    assert episode is not None
    assert len(episode.actions) < SO101_GOAL_SPEC.horizon
    assert not episode.terminated[:-1].any() and episode.terminated[-1]
    assert episode.metadata["final_error_m"] <= 0.01
    path = tmp_path / "demos.npz"
    real_episode = replace(episode, metadata={**episode.metadata, "source": "real"})
    DemoDataset((episode, real_episode)).save(path)
    restored = DemoDataset.load(path)

    assert restored.control_config == control
    assert [item.metadata["source"] for item in restored.episodes] == ["sim", "real"]
    np.testing.assert_allclose(restored.episodes[0].actions, episode.actions)
    assert restored.goal_episodes[0].actions.shape == (
        len(episode.actions),
        SO101_GOAL_SPEC.action_dim,
    )
    assert episode.metadata["action_mode"] == "joint_delta_command+absolute_gripper"
    legacy = replace(episode, observations=episode.observations[:, :25].copy())
    with pytest.raises(ValueError, match="observations must have shape"):
        legacy.validate(SO101_GOAL_SPEC)
    DemoDataset((legacy,)).save(tmp_path / "legacy.npz")
    assert DemoDataset.load(tmp_path / "legacy.npz").episodes[0].observations.shape[-1] == 25
    old_action_episode = replace(episode, actions=episode.actions[:, :4])
    with pytest.raises(ValueError, match="actions must have shape"):
        old_action_episode.validate(SO101_GOAL_SPEC)

    replay_env = SO101GoalEnv(control=restored.control_config)
    replay_env.reset(seed=episode.metadata["seed"])
    for step, action in enumerate(episode.actions):
        observation, reward, terminated, truncated, info = replay_env.step(action)
        np.testing.assert_allclose(observation["observation"], episode.observations[step + 1])
        assert reward == pytest.approx(episode.rewards[step])
        assert terminated == (step == len(episode.actions) - 1)
        assert not truncated
    assert info["picked"] and info["cube_inside_frame"] and info["cube_on_table"]
    assert info["is_success"] and not info["cube_gripper_contact"]
    replay_env.close()
