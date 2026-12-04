import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from config import CONTROLLED_PLACEMENT, LEGACY_XML, SO101_GOAL_SPEC
from demos.collect import ScriptedDemonstrator, coverage_targets, retreat_rise_mm
from demos.dataset import (
    DemoDataset,
    DemoSource,
    PlacementMiss,
    _replay_episode,
    audit_stages,
    checksum,
    load_views,
    render_demos,
)
from demos.grasp_quality import measure_grasp, reject_grasp
from demos.ordered import OPEN, RELEASE_RETREAT_M
from task.env import ARCHIVED_TASK, SO101_CONTROL, FrameEnv, VisualFrameEnv


def test_three_side_demo_quotas_are_exact():
    targets = coverage_targets(100, exclude_far=True)
    totals = Counter()
    for (side, _), n in targets.items():
        totals[side] += n
    assert totals == {"+y": 40, "-y": 40, "base": 20}
    assert set(targets.values()) == {10}


def test_horizontal_demo_carries_its_home_through_save_and_replay(tmp_path):
    task = replace(ARCHIVED_TASK, exclude_far_starts=True, home_wrist_roll_deg=-90)
    with FrameEnv(task=task) as env:
        demo = ScriptedDemonstrator(env).collect(60000, pitch=83, roll=-90)
    assert demo is not None
    demo.metadata["exclude_far_starts"] = True
    path = tmp_path / "demos.npz"
    DemoDataset((demo,)).save(path)
    dataset = DemoDataset.load(path)
    assert dataset.task_config == task
    with FrameEnv(task=dataset.task_config) as env:
        replay = _replay_episode(env, dataset.episodes[0])
        np.testing.assert_array_equal(replay.observations, demo.observations)
    with FrameEnv(task=ARCHIVED_TASK) as wrong, pytest.raises(ValueError, match="wrist home"):
        _replay_episode(wrong, demo)


def test_horizontal_retreat_starts_after_landing_and_survives_plain_replay(tmp_path):
    task = replace(ARCHIVED_TASK, exclude_far_starts=True, home_wrist_roll_deg=-90)
    physical = replace(task, placement_rule=CONTROLLED_PLACEMENT)
    with FrameEnv(task=task) as legacy, FrameEnv(task=physical, demo_stages=True) as scripted:
        old = ScriptedDemonstrator(legacy).collect(60003, pitch=90, roll=-90)
        new = ScriptedDemonstrator(scripted).collect(60003, pitch=90, roll=-90)
        assert old is not None and new is not None
        assert new.metadata["release_retreat_m"] == RELEASE_RETREAT_M
        stages = new.metadata["phase_steps"]
        start = len(new.actions) - stages["retreat"] - stages.get("hold", 0)
        land = scripted.controlled.landing_tick
        # The first retreat command is issued on the first 25 Hz boundary after touchdown.
        assert (start - 1) * scripted.world.substeps < land <= start * scripted.world.substeps
        np.testing.assert_array_equal(new.actions[:start], old.actions[:start])
        assert np.all(new.actions[start:, 5] == 1) and np.any(new.actions[start:, :5] != 0)
        assert retreat_rise_mm(new) > 5
    with FrameEnv(task=physical) as grader:
        with pytest.raises(PlacementMiss, match="no_stable"):
            _replay_episode(grader, old)
        assert grader.progress is None
        replay = _replay_episode(grader, new)
        np.testing.assert_array_equal(replay.observations, new.observations)
        np.testing.assert_array_equal(replay.rewards, new.rewards)
        assert replay.metadata["confirm_tick"] - land >= grader.controlled.dwell_ticks
    new.metadata["exclude_far_starts"] = True
    dataset = DemoDataset((new,))
    path = tmp_path / "demos.npz"
    dataset.save(path)
    verified, report = audit_stages(
        DemoSource(path, dataset, checksum(path)), placement_rule=CONTROLLED_PLACEMENT
    )
    assert report["counts"] == dict.fromkeys(
        ("aligned", "grasped", "lifted", "carried", "placed"), 1
    )
    np.testing.assert_array_equal(verified[0].actions, new.actions)


def test_horizontal_expert_does_not_retract_without_landing():
    task = replace(
        ARCHIVED_TASK,
        exclude_far_starts=True,
        home_wrist_roll_deg=-90,
        placement_rule=CONTROLLED_PLACEMENT,
    )
    with FrameEnv(task=task, demo_stages=True) as env:
        expert = ScriptedDemonstrator(env)
        assert expert.collect(60002, pitch=90, roll=-90) is None
        assert env.controlled.landing_tick == 0 and "retreat" not in expert.phase_steps


def test_late_retreat_can_pass_placement_without_showing_upward_motion():
    task = replace(
        ARCHIVED_TASK,
        exclude_far_starts=True,
        home_wrist_roll_deg=-90,
        placement_rule=CONTROLLED_PLACEMENT,
    )
    with FrameEnv(task=task, demo_stages=True) as env:
        demo = ScriptedDemonstrator(env).collect(60117, pitch=80, roll=-90)
        assert demo is not None and env.controlled.confirm_tick > 0
        assert demo.metadata["phase_steps"]["retreat"] > 0 and retreat_rise_mm(demo) < 0


def test_reference_sysid_demos_match_the_collection_record():
    folder = Path(__file__).resolve().parents[1] / "data/sysid-40ms"
    source = DemoSource.load(folder / "demos.npz", for_training=True)
    report = json.loads((folder / "demos.collection.json").read_text())
    episodes = source.dataset.episodes
    assert source.sha256 == report["demo_sha256"]
    assert {d.metadata["robot_xml_sha256"] for d in episodes} == {report["robot_xml_sha256"]}
    assert len({d.metadata["seed"] for d in episodes}) == report["verified_placements"] == 100
    assert Counter(d.metadata["collection_side"] for d in episodes) == dict.fromkeys(
        ("base", "far", "+y", "-y"), 25
    )
    assert sum(len(d.actions) for d in episodes) == report["transitions"]


def test_ordered_set_covers_the_same_resets_without_reusing_old_labels():
    folder = Path(__file__).resolve().parents[1] / "data"
    source = DemoSource.load(folder / "ordered-demos/demos.npz", for_training=True)
    report = json.loads(source.path.with_suffix(".collection.json").read_text())
    original = DemoSource.load(folder / "sysid-40ms/demos.npz")
    previous = {d.metadata["seed"]: d for d in original.dataset.episodes}
    saved = source.dataset.episodes
    assert report["source_sha256"] == source.sha256 != original.sha256 == report["reference_sha256"]
    assert set(report["counts"].values()) == {100}
    assert len(set(previous) & {d.metadata["seed"] for d in saved}) == 100
    assert Counter(
        (d.metadata["collection_side"], d.metadata["collection_bin"]) for d in saved
    ) == coverage_targets(100)
    for demo, trial in zip(saved, report["trials"], strict=True):
        old = previous[trial["seed"]]
        np.testing.assert_array_equal(demo.observations[0], old.observations[0])
        np.testing.assert_array_equal(demo.desired_goal, old.desired_goal)
        for key in ("reset_cube_yaw_deg", "reset_frame_yaw_deg"):
            assert demo.metadata[key] == pytest.approx(old.metadata[key], abs=1e-12)
        assert not np.array_equal(demo.actions, old.actions)
        assert (
            trial["aligned_at"]
            < trial["close_at"]
            <= trial["grasped_at"]
            <= trial["close_end"]
            < trial["lifted_at"]
        )
        assert trial["lifted_at"] <= trial["carried_at"] < trial["placed_at"] == len(demo.actions)
        start, end = trial["close_at"] - 1, trial["close_end"]
        assert np.all(demo.actions[:start, 5] == 1)
        assert np.all(demo.actions[start:end] == [0, 0, 0, 0, 0, -1])
        assert np.all(demo.observations[start : end + 1, 25:30] == demo.observations[start, 25:30])


def test_ordered_expert_does_not_close_if_the_jaws_never_align(monkeypatch):
    monkeypatch.setattr("task.env.grasp_windows", lambda *args: (False, False))
    with FrameEnv(task=ARCHIVED_TASK) as env:
        expert = ScriptedDemonstrator(env)
        assert expert.collect(50_001) is None
        assert expert.failure_reason == "alignment"
        assert OPEN > 0  # The scripted approach uses a partially open, not fully open, gripper.
        np.testing.assert_allclose(np.asarray(expert.actions)[:, 5], OPEN)


def test_clearance_demos_match_all_resets_and_pass_close_quality():
    folder = Path(__file__).resolve().parents[1] / "data"
    old, new = (
        DemoSource.load(folder / name / "demos.npz")
        for name in ("ordered-demos", "clearance-demos")
    )
    by_seed = {ep.metadata["seed"]: ep for ep in old.dataset.episodes}
    assert len(by_seed) == len(new.dataset.episodes) == 100
    report = json.loads(new.path.with_suffix(".collection.json").read_text())
    assert report["source_sha256"] == new.sha256 and report["reference_sha256"] == old.sha256
    assert set(report["counts"].values()) == {100}
    assert report["saved_by_side"] == dict.fromkeys(("base", "far", "+y", "-y"), 25)
    for ep in new.dataset.episodes:
        ref = by_seed.pop(ep.metadata["seed"])
        np.testing.assert_array_equal(ep.observations[0], ref.observations[0])
        np.testing.assert_array_equal(ep.desired_goal, ref.desired_goal)
        for key in (
            "reset_cube_yaw_deg",
            "reset_frame_yaw_deg",
            "collection_side",
            "collection_bin",
        ):
            assert ep.metadata[key] == ref.metadata[key]
        assert not reject_grasp(ep.metadata["grasp_quality"])
    assert not by_seed

    # Seed 50001 used to hit the cube while open. Check live physics, not just saved flags.
    with FrameEnv(task=new.dataset.task_config) as env:
        a, b = (
            next(ep for ep in src.dataset.episodes if ep.metadata["seed"] == 50001)
            for src in (old, new)
        )
        before, after = (measure_grasp(env, ep) for ep in (a, b))
        assert before["preclose_fixed_contact"] and not reject_grasp(after)
        assert after["close_peak_xy_mm"] < before["close_peak_xy_mm"]


def test_existing_frame_demos_still_replay():
    # Not bundled in the wheel. CI can still exercise the collector in the test below.
    source = Path(__file__).resolve().parents[1] / "data/so101-dr-from-scratch/demos.npz"
    if not source.is_file():
        pytest.skip("local 100-demo reference is not present")
    dataset = DemoDataset.load(source)
    assert len(dataset.episodes) == 100
    with FrameEnv(task=dataset.task_config, control=dataset.control_config) as env:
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
    # One reference SysID placement exercises both camera caches and terminal timing.
    path = Path(__file__).resolve().parents[1] / "data/sysid-40ms/demos.npz"
    source_episodes = DemoSource.load(path, for_training=True).dataset.episodes
    demo = next(ep for ep in source_episodes if ep.metadata["seed"] == 50_022)
    path = tmp_path / "demos.npz"
    data = DemoDataset((demo,))
    data.save(path)
    source = DemoSource(path, data, checksum(path))
    render_demos(source)
    report = source.view_manifest()
    assert report["successful_placements"] == 1
    inputs = []
    for depth in (False, True):
        with VisualFrameEnv(task=source.training_task, visual_dr=True, external_depth=depth) as env:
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
        VisualFrameEnv(task=source.training_task, visual_dr=True) as env,
        pytest.raises(ValueError, match="validation report"),
    ):
        load_views(source.views, env, report)
    with pytest.raises(FileExistsError):
        render_demos(source)


def test_masked_cache_supplies_plain_rgb_without_changing_the_transitions(tmp_path):
    source_path = Path(__file__).resolve().parents[1] / "data/sysid-40ms/demos.npz"
    demo = next(
        ep for ep in DemoSource.load(source_path).dataset.episodes if ep.metadata["seed"] == 50_022
    )
    path = tmp_path / "demos.npz"
    dataset = DemoDataset((demo,))
    dataset.save(path)
    source = DemoSource(path, dataset, checksum(path))
    report = render_demos(source, goal_mask=True)
    results = []
    for masked in (False, True):
        with VisualFrameEnv(task=dataset.task_config, visual_dr=True, goal_mask=masked) as env:
            (ep,) = load_views(source.mask_views, env, report)
            results.append(ep)
    plain, masked = results
    assert set(plain.actor_observations) == {"proprio", "rgb"}
    assert set(masked.actor_observations) == {"proprio", "rgb", "goal_mask"}
    for key in plain.actor_observations:
        np.testing.assert_array_equal(plain.actor_observations[key], masked.actor_observations[key])
    for key in ("actions", "terminated", "observations", "reward_offsets"):
        np.testing.assert_array_equal(getattr(plain, key), getattr(masked, key))


@pytest.mark.parametrize("gripper_delay_s", (0.04, 0.08))
def test_scripted_demo_round_trips_through_shared_schema(
    tmp_path: Path, gripper_delay_s: float
) -> None:
    control = replace(SO101_CONTROL, gripper_command_latency_s=gripper_delay_s)
    env = FrameEnv(task=replace(ARCHIVED_TASK, robot_xml=LEGACY_XML), control=control)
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

    replay_env = FrameEnv(task=restored.task_config, control=restored.control_config)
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
