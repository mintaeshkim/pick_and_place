"""The short commands must call the existing pipeline without training or moving hardware here."""

import json
import shutil
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import asdict
from unittest.mock import Mock

import numpy as np
import pytest

import deploy
import eval as evaluate
import train
from config import DEFAULT_NUM_ENVS, RLPDConfig, TrainingConfig
from demos.dataset import DemoDataset, DemoEpisode, checksum
from task.env import SO101_CONTROL, SO101_TASK
from task.observations import DEPTH_CONFIG


def test_final_recipe():
    assert DEFAULT_NUM_ENVS == 8 and RLPDConfig().utd_ratio == 1
    for stage in ("state", "rgb"):
        assert RLPDConfig.for_stage(stage).utd_ratio == (4 if stage == "state" else 1)
        settings = TrainingConfig.for_stage(stage)
        assert settings.total_steps == (500_000 if stage == "state" else 1_000_000)
        assert settings.evaluation_interval == (5_000 if stage == "state" else 10_000)
        assert settings.random_steps == settings.update_after == 5_000
        assert (settings.seed, settings.evaluation_episodes, settings.batch_size) == (0, 100, 256)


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


def test_release_assets_and_weights_match_the_training_snapshots():
    manifest = json.loads((train.ROOT / "reference/recipe.json").read_text())
    for path, expected in manifest["sha256"].items():
        assert checksum(train.ROOT / path) == expected, path
    teacher = train.GoalJointPolicy.load(train.ROOT / "data/deployment/state_teacher_215000.pt")
    assert (
        teacher.metadata["training_step"] == manifest["stages"]["state"]["best"]["step"] == 215000
    )
    actor = train.VisionJointPolicy.load(evaluate.DEFAULT_POLICY)
    assert actor.metadata["training_step"] == manifest["stages"]["rgb"]["best"]["step"] == 870000
    assert deploy.DEFAULT_POLICY == evaluate.DEFAULT_POLICY
    contract = manifest["environment"]
    with evaluate.make_eval_env(actor) as env:
        assert train.json_values(asdict(env.task)) == contract["task"]
        assert train.json_values(asdict(env.control_config)) == contract["control"]
        assert env.render_config == contract["render_config"]
        assert env.camera_geometry == contract["cameras"]
        assert env.randomization.ranges == contract["visual_dr"]
        assert env.actuation.nominal_kp.tolist() == contract["actuator_dr"]["nominal_kp"]
        assert env.actuation.nominal_kd.tolist() == contract["actuator_dr"]["nominal_kd"]
        assert env.dynamics.nominal_mass == contract["dynamics_dr"]["nominal_cube_mass_kg"]
    for stage, run in manifest["stages"].items():
        assert train.json_values(asdict(RLPDConfig.for_stage(stage))) == run["agent"]
        assert all(
            run["training"][k] == v for k, v in asdict(TrainingConfig.for_stage(stage)).items()
        )


def test_deployment_actor_loads_without_the_simulator_or_learner():
    # A fresh process catches imports that other tests may already have loaded.
    script = """
import sys
from deploy import VisionJointPolicy
policy = VisionJointPolicy.load("data/deployment/visual_actor_870000_placement97pct.pt")
assert policy.metadata["training_step"] == 870_000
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
            "control_config": asdict(SO101_CONTROL),
            "action_mode": SO101_CONTROL.joint_action_mode,
        },
    )
    DemoDataset((episode,) * 100).save(folder / "demos.npz")
    (views / "validation.json").write_text(
        json.dumps(
            {
                "episodes": 100,
                "successful_placements": 100,
                "external_depth": DEPTH_CONFIG,
                "source_sha256": checksum(folder / "demos.npz"),
            }
        )
    )
    return folder


@pytest.mark.parametrize("stage", ["state", "rgb"])
def test_training_and_export(stage, data, tmp_path, monkeypatch):
    root = tmp_path / "experiment"
    teacher = root / "state/teacher.pt"
    visual = stage != "state"
    if visual:
        teacher.parent.mkdir(parents=True)
        teacher.touch()
    learn, export, load = Mock(), Mock(), Mock()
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
        load.assert_called_once_with(run / "best_checkpoint.pt")
        load.return_value.save.assert_called_once_with(run / "policy.pt")
    else:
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
        {"task": SO101_TASK, "control": SO101_CONTROL, "visual_dr": True, "external_depth": True},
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
