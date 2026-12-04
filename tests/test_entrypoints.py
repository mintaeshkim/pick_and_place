"""The short commands must call the existing pipeline without training or moving hardware here."""

import json
import shutil
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
from unittest.mock import Mock

import numpy as np
import pytest

import deploy
import eval as evaluate
import train
from config import (
    DEFAULT_NUM_ENVS,
    LEGACY_PLACEMENT,
    LEGACY_XML,
    ORDERED_PLACEMENT,
    SYSID_XML,
    RLPDConfig,
    TrainingConfig,
)
from demos.dataset import DemoDataset, DemoEpisode, DemoError, checksum
from task.env import ARCHIVED_TASK, SO101_CONTROL, SO101_TASK
from task.observations import DEPTH_CONFIG, MASK_CONFIG
from task.world import ASSETS


def test_three_side_pipeline_rejects_four_side_source_before_start(data, tmp_path):
    root = tmp_path / "new-run"
    with pytest.raises(SystemExit, match="four-side demo set"):
        train.main(
            [
                "pipeline",
                "--controlled-placement",
                "--exclude-far",
                "--data-dir",
                str(data),
                "--run-root",
                str(root),
            ]
        )
    assert not root.exists()


def test_final_recipe():
    assert DEFAULT_NUM_ENVS == 8 and RLPDConfig().utd_ratio == 1
    assert SO101_TASK.robot_xml == LEGACY_XML and ARCHIVED_TASK.robot_xml == SYSID_XML
    for stage in ("state", "rgb", "rgbd"):
        settings = TrainingConfig.for_stage(stage)
        assert settings.total_steps == (2_000_000 if stage == "rgb" else 1_000_000)
        assert settings.evaluation_interval == (5_000 if stage == "state" else 10_000)
        assert settings.random_steps == settings.update_after == 5_000
        assert (settings.seed, settings.evaluation_episodes, settings.batch_size) == (0, 100, 256)


@pytest.mark.parametrize(
    ("recipe", "case"),
    [
        (recipe, case)
        for recipe in ("ordered", "masked", "asymmetric")
        for case in ("complete", "short_state", "wrong_teacher", "bad_cache", "bad_state")
    ]
    + [("masked", "wrong_hash"), ("asymmetric", "wrong_hash"), ("external_mask", "complete")],
)
def test_pipeline_hands_off_only_to_matching_best_after_success(
    tmp_path, monkeypatch, recipe, case
):
    folder, root = tmp_path / "data", tmp_path / "run"
    folder.mkdir()
    (folder / "demos.npz").touch()
    calls = []
    flags = {
        "ordered": [],
        "masked": ["--direct", "--controlled-placement"],
        "asymmetric": ["--controlled-placement"],
        "external_mask": ["--controlled-placement"],
    }[recipe]
    extra = ["--external-goal-mask"] if recipe == "external_mask" else []
    export = root / "state" / ("policy.pt" if recipe == "masked" else "teacher.pt")
    cache = Mock()
    cache.wait.return_value = int(case == "bad_cache")
    cache.poll.return_value = None if case == "bad_state" else cache.wait.return_value

    def start_cache(cmd, **kwargs):
        calls.append(cmd[3])
        assert cmd[3:] == ["demos", "--data-dir", str(folder), *flags]
        return nullcontext(cache)

    def learn(cmd, **kwargs):
        stage = cmd[3]
        calls.append(stage)
        common = ["--data-dir", str(folder), *flags, "--run-root", str(root)]
        assert kwargs["check"] and cmd[4 : 4 + len(common)] == common
        if stage == "state":
            if case == "bad_state":
                raise subprocess.CalledProcessError(1, cmd)
            state = root / stage
            state.mkdir()
            last_step = 999_992 if case == "short_state" else 1_000_000
            (state / "evaluation.csv").write_text(f"step\n{last_step}\n")
            (state / "best_evaluation.json").write_text('{"step": 350000}')
            (state / "best_checkpoint.pt").write_bytes(b"best")
            export.touch()
        else:
            assert cmd[4 + len(common) :] == ["--teacher", str(export), *extra]

    teacher = Mock(
        metadata={
            "training_step": 345_000 if case == "wrong_teacher" else 350_000,
            "source_sha256": "other" if case == "wrong_hash" else sha256(b"best").hexdigest(),
        }
    )
    monkeypatch.setattr(train.GoalJointPolicy, "load", Mock(return_value=teacher))
    monkeypatch.setattr(train.subprocess, "Popen", start_cache)
    monkeypatch.setattr(train.subprocess, "run", learn)
    with (
        nullcontext()
        if case == "complete"
        else pytest.raises((SystemExit, subprocess.CalledProcessError))
    ):
        train.main(["pipeline", *flags, *extra, "--data-dir", str(folder), "--run-root", str(root)])
    assert calls == (["demos", "state", "rgb"] if case == "complete" else ["demos", "state"])
    assert cache.terminate.called == (case == "bad_state")
    with pytest.raises(SystemExit, match="already exist"):
        train.main(["pipeline", *flags, *extra, "--data-dir", str(folder), "--run-root", str(root)])


def test_curve_compares_all_and_only_matching_evaluations(tmp_path):
    reference, candidate = tmp_path / "a", tmp_path / "b"
    settings = {"seed": 0, "evaluation_interval": 10000, "evaluation_episodes": 100}
    for path, rows in (
        (reference, ["10000,.2,.3", "20000,.7,.8", "30000,.9,.95"]),
        (candidate, ["10000,.3,.4", "30000,.9,.96"]),
    ):
        path.mkdir()
        (path / "run_config.json").write_text(json.dumps({"training_config": settings}))
        (path / "evaluation.csv").write_text(
            "step,success_rate,lift_success_rate\n" + "\n".join(rows)
        )
    report = evaluate.compare(reference, candidate, full_curve=True)
    assert [row["step"] for row in report["matched_curve"]] == [10000, 30000]
    assert report["latest_matched"]["candidate"]["lift"] == 0.96


def test_phase_comparison_uses_stage_rates_even_when_timing_csv_exists(tmp_path):
    a, b = tmp_path / "baseline", tmp_path / "phase"
    for run, step, metrics in ((a, 125000, ".17,.25,.62,.30"), (b, 5000, "0,0,.01,0")):
        run.mkdir()
        (run / "run_config.json").write_text(
            json.dumps(
                {
                    "training_config": {
                        "seed": 0,
                        "evaluation_interval": 5000,
                        "evaluation_episodes": 100,
                    }
                }
            )
        )
        (run / "evaluation.csv").write_text(
            f"step,success_rate,lift_success_rate,alignment_rate,grasp_rate\n{step},{metrics}\n"
        )
        (run / "evaluation_time.csv").write_text(
            f"step,success_rate,lift_success_rate,elapsed_seconds\n{step},{','.join(metrics.split(',')[:2])},30\n"
        )
    report = evaluate.compare(a, b)
    assert report["candidate"]["latest"]["elapsed_seconds"] == 30
    assert report["vs_reference_best"] == {
        "reference_step": 125000,
        "candidate_at_reference_step": None,
        "candidate_latest_delta_pp": {
            "alignment": -61.0,
            "grasp": -30.0,
            "lift": -25.0,
            "placement": -17.0,
        },
        "candidate_best_delta_pp": report["vs_reference_best"]["candidate_latest_delta_pp"],
    }


def test_phase_flag_applies_to_state_training_and_demo_replay_only(data, tmp_path, monkeypatch):
    verify, learn = Mock(return_value=[]), Mock()
    monkeypatch.setattr(train, "verified_stage_demos", verify)
    monkeypatch.setattr(train, "train_stage", learn)
    monkeypatch.setattr(train, "export_teacher", Mock())
    train.main(
        ["state", "--observe-phase", "--data-dir", str(data), "--run-root", str(tmp_path / "ab")]
    )
    assert verify.call_args.kwargs == {"observe_phase": True}
    assert learn.call_args.kwargs["observe_phase"]
    for stage in ("rgb", "pipeline"):
        with pytest.raises(SystemExit):
            train.main([stage, "--observe-phase"])


def test_shipped_actor_matches_pre_refactor_baseline():
    manifest = json.loads((train.ROOT / "tests/fixtures/pipeline_baseline.json").read_text())
    path = "data/deployment/visual_actor_800000.pt"
    assert checksum(train.ROOT / path) == manifest["sha256"][path]


def test_deployment_actor_loads_without_the_simulator_or_learner():
    # A fresh process catches imports that other tests may already have loaded.
    script = """
import sys
from deploy import VisionJointPolicy
policy = VisionJointPolicy.load("data/deployment/visual_actor_800000.pt")
assert policy.metadata["training_step"] == 800_000
unneeded = {"mujoco", "rl.rlpd", "rl.loop", "rl.replay", "lerobot", "pyrealsense2"}
assert unneeded.isdisjoint(sys.modules)
"""
    subprocess.run([sys.executable, "-c", script], cwd=train.ROOT, check=True)


@pytest.fixture
def data(tmp_path):
    # A tiny but valid source exercises the real preflight without rendering or training.
    folder = tmp_path / "data with spaces"
    views = folder / "rgbd"
    views.mkdir(parents=True)
    episode = DemoEpisode(
        np.zeros((2, 37), np.float32),
        np.zeros((2, 3), np.float32),
        np.zeros(3, np.float32),
        np.zeros((1, 6), np.float32),
        np.zeros(1, np.float32),
        np.ones(1, np.float32),
        {
            "source": "sim",
            "scene": "vision",
            "goal_type": "frame",
            "initial_yaw_range_deg": SO101_TASK.initial_yaw_range_deg,
            "robot_xml": SYSID_XML,
            "robot_xml_sha256": checksum(ASSETS / "robotstudio_so101" / SYSID_XML),
            "control_config": asdict(SO101_CONTROL),
            "action_mode": SO101_CONTROL.joint_action_mode,
        },
    )
    DemoDataset((episode,) * 100).save(folder / "demos.npz")
    (views / "validation.json").write_text(
        json.dumps(
            {
                "episodes": 100,
                "placement_rule": ORDERED_PLACEMENT,
                "successful_placements": 100,
                "external_depth": DEPTH_CONFIG,
                "source_sha256": checksum(folder / "demos.npz"),
            }
        )
    )
    return folder


@pytest.mark.parametrize("stage", ["state", "rgb", "rgbd"])
def test_training_and_export(stage, data, tmp_path, monkeypatch):
    root = tmp_path / "experiment"
    teacher = root / "state/teacher.pt"
    visual = stage != "state"
    if visual:
        teacher.parent.mkdir(parents=True)
        teacher.touch()
    learn, export, load = Mock(), Mock(), Mock()
    verify = Mock(return_value=[])
    monkeypatch.setattr(train, "verified_stage_demos", verify)
    monkeypatch.setattr(train, "train_stage", learn)
    monkeypatch.setattr(train, "export_teacher", export)
    monkeypatch.setattr(train.VisionJointPolicy, "from_checkpoint", load)
    train.main([stage, "--data-dir", str(data), "--run-root", str(root)])
    run = root / stage
    learn.assert_called_once()
    name, source, run_path, teacher_arg, resume = learn.call_args.args
    assert (name, run_path, teacher_arg, resume) == (stage, run, teacher if visual else None, None)
    assert source.path == data / "demos.npz" and len(source.dataset.episodes) == 100
    assert learn.call_args.kwargs["view_report"] == (source.view_manifest() if visual else None)
    if visual:
        verify.assert_not_called()
        load.assert_called_once_with(run / "best_checkpoint.pt")
        load.return_value.save.assert_called_once_with(run / "policy.pt")
    else:
        verify.assert_called_once_with(source, observe_phase=False)
        export.assert_called_once_with(run / "best_checkpoint.pt", run / "teacher.pt")
    with pytest.raises(SystemExit, match="already exists"):
        train.main([stage, "--data-dir", str(data), "--run-root", str(root)])


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [("action_mode", "cartesian", "joint control"), ("initial_yaw_range_deg", 0.0, "yaw")],
)
def test_source_checks_every_demo_before_claiming_a_run(data, tmp_path, field, value, error):
    path = data / "demos.npz"
    dataset = DemoDataset.load(path)
    dataset.episodes[-1].metadata[field] = value
    dataset.save(path)
    root = tmp_path / "new run"
    with pytest.raises(SystemExit, match=error):
        train.main(["state", "--data-dir", str(data), "--run-root", str(root)])
    assert not root.exists()


def test_new_training_rejects_legacy_demos_before_creating_a_run(data, tmp_path):
    path = data / "demos.npz"
    dataset = DemoDataset.load(path)
    for episode in dataset.episodes:
        episode.metadata.pop("robot_xml", None)
    dataset.save(path)
    root = tmp_path / "run"
    with pytest.raises(SystemExit, match="requires SysID demos"):
        train.main(["state", "--data-dir", str(data), "--run-root", str(root)])
    assert not root.exists()


def test_failed_stage_audit_blocks_state_before_creating_run(data, tmp_path, monkeypatch):
    root = tmp_path / "untouched"
    monkeypatch.setattr(
        train, "verified_stage_demos", Mock(side_effect=DemoError("stage audit failed"))
    )
    monkeypatch.setattr(train, "train_stage", lambda *a, **kw: pytest.fail("started learner"))
    with pytest.raises(SystemExit, match="stage audit failed"):
        train.main(["state", "--data-dir", str(data), "--run-root", str(root)])
    assert not root.exists()


@pytest.mark.parametrize(
    ("key", "value"), [("episodes", 99), ("successful_placements", 99), ("external_depth", None)]
)
def test_rgb_stage_requires_the_complete_shared_cache(data, tmp_path, key, value):
    manifest = data / "rgbd/validation.json"
    report = json.loads(manifest.read_text())
    manifest.write_text(json.dumps({**report, key: value}))
    root = tmp_path / "new run"
    with pytest.raises(SystemExit, match="does not match the RGB-D demos"):
        train.main(["rgb", "--data-dir", str(data), "--run-root", str(root)])
    assert not root.exists()


def test_direct_runs_do_not_need_or_load_a_state_teacher(data, tmp_path, monkeypatch):
    root = tmp_path / "independent"
    cache = data / "rgb-goalmask"
    cache.mkdir()
    baseline = json.loads((data / "rgbd/validation.json").read_text())
    (cache / "validation.json").write_text(
        json.dumps(
            {
                **baseline,
                "external_depth": None,
                "goal_mask": MASK_CONFIG,
                "placement_rule": LEGACY_PLACEMENT,
            }
        )
    )
    learn, physical = Mock(), Mock(return_value=[])
    monkeypatch.setattr(train, "train_stage", learn)
    monkeypatch.setattr(train, "physical_demos", physical)
    monkeypatch.setattr(train.VisionJointPolicy, "from_checkpoint", Mock())
    monkeypatch.setattr(train, "export_teacher", Mock())
    for stage in ("rgb", "state"):  # deliberately start RGB before a state directory exists
        train.main([stage, "--direct", "--data-dir", str(data), "--run-root", str(root)])
        assert learn.call_args.args[3:5] == (None, None)  # no teacher path or resume checkpoint
        assert learn.call_args.kwargs["direct"] and not learn.call_args.kwargs["observe_phase"]
        if stage == "rgb":
            assert learn.call_args.kwargs["view_report"]["goal_mask"] == MASK_CONFIG
        else:
            physical.assert_called_once()
    for forbidden in (["--teacher", "unused.pt"], ["--observe-phase"]):
        with pytest.raises(SystemExit):
            train.main(["rgb", "--direct", *forbidden])


def test_unversioned_rgbd_cache_is_not_evidence_for_ordered_placement(data, tmp_path):
    manifest = data / "rgbd/validation.json"
    report = json.loads(manifest.read_text())
    del report["placement_rule"]  # the old cache also advertised 100/100
    manifest.write_text(json.dumps(report))
    root = tmp_path / "new run"
    with pytest.raises(SystemExit, match="different placement rule"):
        train.main(["rgbd", "--data-dir", str(data), "--run-root", str(root)])
    assert not root.exists()


def test_resume_reuses_frozen_teacher_and_rejects_changed_demos(data, tmp_path, monkeypatch):
    best = tmp_path / "previous/best_checkpoint.pt"
    best.parent.mkdir()
    best.write_bytes(b"unchanged")
    root = tmp_path / "run"
    args = ["rgb", "--data-dir", str(data), "--run-root", str(root)]
    exported = root / "rgb/teacher.pt"
    export, learn = Mock(), Mock()
    monkeypatch.setattr(train, "export_teacher", export)
    monkeypatch.setattr(train, "train_stage", learn)
    monkeypatch.setattr(train.VisionJointPolicy, "from_checkpoint", Mock())
    train.main([*args, "--teacher", str(best)])
    export.assert_called_once_with(best, exported)
    assert learn.call_args.args[-2:] == (exported, None) and best.read_bytes() == b"unchanged"
    exported.touch()
    checkpoint = exported.parent / "checkpoint.pt"
    checkpoint.touch()
    (exported.parent / "run_config.json").write_text(
        json.dumps(
            {
                "teacher_checkpoint": str(exported),
                "task_config": {"placement_rule": ORDERED_PLACEMENT},
                "num_envs": 8,
                "agent_config": {"utd_ratio": 1},
                "demo_source_sha256": checksum(data / "demos.npz"),
            }
        )
    )
    train.main([*args, "--resume"])
    assert learn.call_args.args[-2:] == (exported, checkpoint)
    changed = DemoDataset.load(data / "demos.npz")
    changed.episodes[0].metadata["seed"] = 1
    changed.save(data / "demos.npz")
    with pytest.raises(SystemExit, match="Cannot resume"):
        train.main([*args, "--resume"])


def test_shared_demo_cache_is_never_overwritten(data, monkeypatch):
    def small_collection(path):
        path.parent.mkdir()
        shutil.copyfile(data / "demos.npz", path)

    collect, render, validate = Mock(side_effect=small_collection), Mock(), Mock()
    monkeypatch.setattr(train, "collect", collect)
    monkeypatch.setattr(train, "render_demos", render)
    monkeypatch.setattr(train, "load_views", validate)
    monkeypatch.setattr(train, "VisualFrameEnv", lambda **kw: nullcontext(kw))
    train.main(["demos", "--data-dir", str(data)])
    validate.assert_called_once_with(
        data / "rgbd",
        {
            "task": ARCHIVED_TASK,
            "control": SO101_CONTROL,
            "visual_dr": True,
            "external_depth": True,
        },
        json.loads((data / "rgbd/validation.json").read_text()),
    )
    collect.assert_not_called()
    render.assert_not_called()
    path = data / "rgbd/validation.json"
    report = json.loads(path.read_text())
    path.write_text(json.dumps({**report, "source_sha256": "mismatch"}))
    with pytest.raises(SystemExit, match="does not match"):
        train.main(["demos", "--data-dir", str(data)])
    new = data.parent / "fresh"
    train.main(["demos", "--data-dir", str(new)])
    collect.assert_called_once_with(new / "demos.npz")
    render.assert_called_once()
    (source,) = render.call_args.args
    assert source.path == new / "demos.npz" and source.views == new / "rgbd"


def test_collect_only_opens_no_camera_cache_or_training_stage(tmp_path, monkeypatch):
    collect = Mock()
    monkeypatch.setattr(train, "collect", collect)
    monkeypatch.setattr(train, "render_demos", lambda *a: pytest.fail("rendered views"))
    monkeypatch.setattr(train, "train_stage", lambda *a, **kw: pytest.fail("started a learner"))
    train.main(["collect-demos", "--data-dir", str(tmp_path)])
    collect.assert_called_once_with(tmp_path / "demos.npz")


def test_collect_command_refuses_to_overwrite_a_dataset(data):
    before = checksum(data / "demos.npz")
    with pytest.raises(SystemExit, match="Will not overwrite"):
        train.main(["collect-demos", "--data-dir", str(data)])
    assert checksum(data / "demos.npz") == before


def test_resume_without_data_override_uses_its_recorded_demo_directory(tmp_path, data, monkeypatch):
    root = tmp_path / "experiment"
    run = root / "state"
    run.mkdir(parents=True)
    (run / "run_config.json").write_text(json.dumps({"demos": str(data / "demos.npz")}))
    start = Mock()
    monkeypatch.setattr(train, "train", start)
    train.main(["state", "--run-root", str(root), "--resume"])
    assert start.call_args.args[1] == data


def test_fixed_seed_eval_and_log_comparison(tmp_path, monkeypatch):
    policy = tmp_path / "policy.pt"
    policy.touch()
    load, rollout, compare = Mock(), Mock(return_value={}), Mock(return_value={})
    monkeypatch.setattr(evaluate.VisionJointPolicy, "load", load)
    monkeypatch.setattr(evaluate, "evaluate_policy", rollout)
    monkeypatch.setattr(evaluate, "compare", compare)
    evaluate.main(["--policy", str(policy), "--record-seeds", "1000000", "1000099"])
    rollout.assert_called_once_with(
        load.return_value, tmp_path / "eval", 100, 1_000_000, [1000000, 1000099]
    )
    with pytest.raises(SystemExit):
        evaluate.main(["--policy", str(policy), "--record-seeds", "4"])
    evaluate.main(["--compare", str(tmp_path / "a"), str(tmp_path / "b")])
    compare.assert_called_once_with(tmp_path / "a", tmp_path / "b")


def test_deploy_uses_the_existing_driver_and_read_only_default(tmp_path, monkeypatch):
    runner = Mock(
        return_value={
            "status": "completed",
            "completed_steps": 1,
            "commands_sent": 0,
            "inference_ms": {},
        }
    )
    policy = Mock(
        metadata={"training_step": 800000},
        camera_sizes={"wrist": (360, 640), "external": (480, 640)},
        external_depth=False,
    )
    monkeypatch.setattr(deploy.VisionJointPolicy, "load", lambda *args: policy)
    monkeypatch.setattr(deploy, "RGBCamera", lambda *a, **kw: nullcontext(Mock()))
    monkeypatch.setattr(deploy, "LeRobotSO101", lambda *a, **kw: nullcontext(Mock()))
    monkeypatch.setattr(deploy.time, "sleep", lambda _: None)
    monkeypatch.setattr(deploy, "run_episode", runner)
    cameras = ["--wrist", "uvc:0", "--external", "realsense:TEST"]
    robot = ["--port", "test", "--robot-id", "test"]
    monkeypatch.setattr(
        sys,
        "argv",
        ["deploy.py", "--policy", "policy.pt", *cameras, *robot, "--output", str(tmp_path / "dry")],
    )
    deploy.main()
    assert runner.call_args.kwargs["execute"] is False
    assert runner.call_args.kwargs["home"] is False
    deploy.main([*sys.argv[1:], "--home", "--execute"])
    assert runner.call_args.kwargs["home"] is True and runner.call_args.kwargs["execute"] is True
