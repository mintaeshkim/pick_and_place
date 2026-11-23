from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from config import SO101_GOAL_SPEC
from demos.collect import ScriptedDemonstrator
from demos.dataset import DemoDataset, DemoSource, checksum, load_views, render_demos
from task.env import SO101_CONTROL, FrameEnv, VisualFrameEnv


def test_existing_frame_demos_still_replay():
    # Not bundled in the wheel. CI can still exercise the collector in the test below.
    source = Path(__file__).resolve().parents[1] / "data/so101-dr-from-scratch/demos.npz"
    if not source.is_file():
        pytest.skip("local 100-demo reference is not present")
    dataset = DemoDataset.load(source)
    assert len(dataset.episodes) == 100
    with FrameEnv(control=dataset.control_config) as env:
        for side in ("base", "far", "+y", "-y"):
            demo = next(ep for ep in dataset.episodes if ep.metadata["collection_side"] == side)
            env.reset(seed=demo.metadata["seed"])
            for i, action in enumerate(demo.actions):
                obs, reward, done, truncated, info = env.step(action)
                # Commands, control costs and terminal timing are the portable contract.
                np.testing.assert_allclose(obs["observation"][25:], demo.observations[i + 1, 25:])
                assert reward == pytest.approx(demo.rewards[i], abs=1e-6)
                assert not truncated and done == bool(demo.terminated[i])
            assert info["picked"] and info["is_success"]


def test_one_shared_cache_for_rgb_and_rgbd(tmp_path):
    # Use one real scripted placement so corruption, alignment and terminal data are all exercised.
    with FrameEnv() as env:
        demo = ScriptedDemonstrator(env).collect(50_001)
    assert demo is not None
    path = tmp_path / "demos.npz"
    data = DemoDataset((demo,))
    data.save(path)
    source = DemoSource(path, data, checksum(path))
    render_demos(source)
    report = source.view_manifest()
    assert report["successful_placements"] == 1
    inputs = []
    for depth in (False, True):
        with VisualFrameEnv(visual_dr=True, external_depth=depth) as env:
            (replay,) = load_views(source.views, env, report)
        np.testing.assert_array_equal(replay.actions, demo.actions)
        np.testing.assert_array_equal(replay.terminated, demo.terminated)
        inputs.append(replay.actor_observations)
    assert "depth" not in inputs[0] and "depth" in inputs[1]
    for key in ("rgb", "proprio"):
        np.testing.assert_array_equal(inputs[0][key], inputs[1][key])

    # RGB must still reject a damaged shared cache, even though its actor never reads depth.
    with (source.views / "depth.npy").open("ab") as stream:
        stream.write(b"corrupt")
    with (
        VisualFrameEnv(visual_dr=True) as env,
        pytest.raises(ValueError, match="validation report"),
    ):
        load_views(source.views, env, report)
    with pytest.raises(FileExistsError):
        render_demos(source)


@pytest.mark.parametrize("gripper_delay_s", (0.04, 0.08))
def test_scripted_demo_round_trips_through_shared_schema(
    tmp_path: Path, gripper_delay_s: float
) -> None:
    control = replace(SO101_CONTROL, gripper_command_latency_s=gripper_delay_s)
    env = FrameEnv(control=control)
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
    assert episode.metadata["action_mode"] == "joint_delta_command+absolute_gripper"
    legacy = replace(episode, observations=episode.observations[:, :25].copy())
    with pytest.raises(ValueError, match="observations must have shape"):
        DemoDataset((legacy,))
    old_action_episode = replace(episode, actions=episode.actions[:, :4])
    with pytest.raises(ValueError, match="actions must have shape"):
        old_action_episode.validate(SO101_GOAL_SPEC)

    replay_env = FrameEnv(control=restored.control_config)
    replay = restored.episodes[0].for_replay(replay_env)
    np.testing.assert_array_equal(replay.actions, episode.actions)
    np.testing.assert_array_equal(
        replay.reward_offsets, -replay_env.command_change_cost(episode.observations[1:])
    )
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
