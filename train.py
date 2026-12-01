"""Prepare 100 demos, train their state teacher, then train an RGB or RGB-D student."""

import argparse
import json
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

import gymnasium as gym
import torch

from config import DEFAULT_NUM_ENVS, DEFAULT_SCENE, LEGACY_XML, RLPDConfig, TrainingConfig
from demos.collect import collect
from demos.dataset import DemoError, DemoSource, checksum, load_views, render_demos
from rl.loop import train_loop
from rl.policy import GoalJointPolicy, VisionActor, VisionJointPolicy, export_teacher
from rl.rlpd import RLPDAgent
from task.dr import ACTUATOR_DR_RANGES, DYNAMICS_DR_RANGES, VISUAL_DR_RANGES
from task.env import FrameEnv, VisualFrameEnv
from task.observations import DEPTH_CONFIG

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data/so101-dr-from-scratch"
DEFAULT_RUN = ROOT / "runs/final"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("demos", "state", "rgb", "rgbd"))
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA, help="shared demo directory")
    parser.add_argument(
        "--run-root",
        type=Path,
        default=DEFAULT_RUN,
        help="experiment directory (default: runs/final)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="continue a stopped training stage")
    mode.add_argument(
        "--teacher", type=Path, help="visual training: state teacher.pt or best_checkpoint.pt"
    )
    args = parser.parse_args(argv)
    if args.teacher and args.stage not in ("rgb", "rgbd"):
        parser.error("--teacher is only for rgb or rgbd")
    data = args.data_dir.resolve()
    try:
        if args.stage == "demos":
            if args.resume or args.run_root.resolve() != DEFAULT_RUN:
                parser.error("demos uses --data-dir, not --resume or --run-root")
            prepare_demos(data)
        else:
            train(args, data)
    except DemoError as error:
        raise SystemExit(str(error)) from error


def prepare_demos(folder):
    path = folder / "demos.npz"
    if not path.exists() and not (folder / "rgbd").exists():
        collect(path)
    source = DemoSource.load(path)
    if source.views.exists():
        report = source.view_manifest()
        with VisualFrameEnv(
            task=source.dataset.task_config,
            control=source.dataset.control_config,
            visual_dr=True,
            external_depth=True,
        ) as env:
            load_views(source.views, env, report)
    else:
        render_demos(source)
    print(f"Ready: 100 demos in {folder} (RGB and external depth).")


def train(args, folder):
    state = args.stage == "state"
    root = args.run_root.resolve()
    run = root / args.stage
    export = run / ("teacher.pt" if state else "policy.pt")
    checkpoint = run / "checkpoint.pt"
    teacher = args.teacher
    if not args.resume and run.exists():
        raise SystemExit(f"{run} already exists. Use a new --run-root, or --resume a stopped run.")
    source = DemoSource.load(folder / "demos.npz")
    if args.resume:
        if not checkpoint.is_file() or not (run / "run_config.json").is_file() or export.exists():
            raise SystemExit(f"No unfinished run to resume in {run}.")
        saved = json.loads((run / "run_config.json").read_text())
        if (
            saved["agent_config"]["utd_ratio"] != 1
            or saved["num_envs"] != 8
            or bool(saved.get("external_depth")) != (args.stage == "rgbd")
            or saved["demo_sha256" if state else "demo_source_sha256"] != source.sha256
        ):
            raise SystemExit(
                "Cannot resume: the saved training recipe or demo source is different."
            )
        if not state:
            teacher = Path(saved["teacher_checkpoint"])
    view_report = None if state else source.view_manifest()
    if not state:
        teacher = (teacher or root / "state/teacher.pt").resolve()
        if not teacher.is_file():
            raise SystemExit(f"Missing {teacher}. Train the state teacher first or pass --teacher.")
    if not args.resume:
        run.mkdir(parents=True)  # Claim a new stage directory; never overwrite another run.

    if not state and teacher.name == "best_checkpoint.pt":
        export_teacher(teacher, run / "teacher.pt")
        teacher = run / "teacher.pt"
    train_stage(
        args.stage,
        source,
        run,
        teacher,
        checkpoint if args.resume else None,
        view_report=view_report,
    )
    best = run / "best_checkpoint.pt"
    if state:
        export_teacher(best, export)
    else:
        VisionJointPolicy.from_checkpoint(best).save(export)
    print(f"Best policy: {export}")


def train_stage(
    stage: str, source: DemoSource, run: Path, teacher_path=None, resume=None, *, view_report=None
):
    """Build the stage's observations and actor, then hand them to the shared training loop."""
    started = time.time()
    training = TrainingConfig.for_stage(stage)
    agent_config = RLPDConfig()
    visual, depth = stage != "state", stage == "rgbd"
    if visual != (teacher_path is not None) or visual != (view_report is not None):
        raise ValueError("visual training needs a frozen state teacher and a demo cache manifest")
    dataset = source.dataset
    options = {
        "task": dataset.task_config,
        "control": dataset.control_config,
        "dynamics_dr": True,
        "actuator_dr": True,
    }
    make_env = (
        partial(VisualFrameEnv, **options, visual_dr=True, external_depth=depth)
        if visual
        else partial(FrameEnv, **options)
    )
    torch.set_num_threads(1)
    torch.manual_seed(training.seed)

    with make_env() as env, make_env() as eval_env:
        spec = env.goal_spec
        world = env.world
        settings = {
            "algorithm": "asymmetric visual GC-RLPD" if visual else "GC-RLPD",
            "scene": DEFAULT_SCENE,
            "control_config": asdict(env.control_config),
            "task_config": asdict(env.task),
            "goal_spec": asdict(spec),
            "action_mode": env.control_config.joint_action_mode,
            "dynamics_dr": {
                **DYNAMICS_DR_RANGES,
                "nominal_cube_mass_kg": env.dynamics.nominal_mass,
            },
            "actuator_dr": {
                **ACTUATOR_DR_RANGES,
                "nominal_kp": env.actuation.nominal_kp.tolist(),
                "nominal_kd": env.actuation.nominal_kd.tolist(),
            },
            "num_envs": DEFAULT_NUM_ENVS,
            "agent_config": asdict(agent_config),
            "seed": training.seed,
            "demonstrations": len(dataset.episodes),
        }
        if env.task.robot_xml == LEGACY_XML:
            settings["task_config"].pop("robot_xml")  # Preserve the legacy resume manifest.
        else:
            settings["robot_xml_sha256"] = dataset.episodes[0].metadata["robot_xml_sha256"]
        if not env.control_config.link_wrist_to_pan:
            settings["control_config"].pop("link_wrist_to_pan")  # Legacy resume manifest.
        actor = teacher = None
        if visual:
            demos = load_views(source.views, env, view_report)
            policy = GoalJointPolicy.load(teacher_path)
            if any(
                json_values(asdict(actual)) != json_values(asdict(expected))
                for actual, expected in (
                    (policy.spec, spec),
                    (policy.task, env.task),
                    (policy.control, env.control_config),
                )
            ):
                raise ValueError("teacher must match the task, observations and control contract")
            policy.actor.to("cuda").requires_grad_(False)
            teacher = policy.action_batch
            actor = VisionActor(spec.action_dim, agent_config, external_depth=depth)
            settings.update(
                camera_geometry=env.camera_geometry,
                render_config=env.render_config,
                visual_dr=VISUAL_DR_RANGES,
                external_depth=DEPTH_CONFIG if depth else None,
                latency_dr=None,
                command_change_weight=env.command_change_weight,
                demo_files=view_report["files"],
                camera_order=view_report["camera_order"],
                rgb_shape=view_report["rgb_shape"],
                proprio_dim=view_report["proprio_dim"],
                demo_source_sha256=source.sha256,
                replay_storage="cuda",
                teacher_regularization={
                    "teacher_step": policy.metadata["training_step"],
                    "sha256": checksum(teacher_path),
                    "initial_weight": 1.0,
                    "decay_start": 0,
                    "decay_end": None,
                },
            )
        else:
            demos = [episode.for_replay(env) for episode in dataset.episodes]
            settings.update(
                demo_sha256=source.sha256,
                actuator_parameters={
                    "kp": world.model.actuator_gainprm[world.actuators, 0].tolist(),
                    "kv": (-world.model.actuator_biasprm[world.actuators, 2]).tolist(),
                    "force_range_nm": world.model.actuator_forcerange[world.actuators].tolist(),
                },
                reward_config={
                    "command_change_weight": env.command_change_weight,
                    "command_change_scale": env.command_change_scale.tolist(),
                    "definition": "goal_reward - weight * sum((issued_target_change / scale)**2)",
                },
            )
        config_path = run / "run_config.json"
        settings = json_values(settings)
        if resume:
            previous = json.loads(config_path.read_text())
            # Old manifests include two inactive fields (future_k=0, updates_per_step=1).
            recipe = previous["training_config"]
            if (
                any(previous.get(k) != v for k, v in settings.items())
                or any(recipe.get(k) != v for k, v in asdict(training).items())
                or recipe.get("future_k", 0) != 0
                or recipe.get("updates_per_step", 1) != 1
            ):
                raise ValueError(
                    "cannot resume with different data, teacher, DR or training settings"
                )
            started = previous["started_at_unix_s"]
        elif config_path.exists():
            raise FileExistsError(config_path)
        else:
            manifest = {
                **settings,
                "device": "cuda",
                "started_at_unix_s": started,
                "training_config": asdict(training),
                "demos": str(source.views if visual else source.path),
                "teacher_checkpoint": str(teacher_path) if teacher_path else None,
            }
            config_path.write_text(json.dumps(manifest, indent=2) + "\n")

        agent = RLPDAgent(spec.state_dim, spec.action_dim, agent_config, "cuda", actor=actor)
        # Keep lane order, reset seeds and visual shared-memory behavior from the reference run.
        lanes = gym.vector.AsyncVectorEnv(
            [make_env] * DEFAULT_NUM_ENVS,
            context="spawn",
            autoreset_mode="Disabled",
            copy=not visual,
        )
        try:
            print(
                f"{stage}: {len(demos)} demos, {DEFAULT_NUM_ENVS} environments, UTD 1, "
                f"{training.total_steps:,} transitions.",
                flush=True,
            )
            return train_loop(
                lanes,
                eval_env,
                agent,
                spec,
                run,
                training,
                resume,
                demos,
                teacher=teacher,
                started_at_unix_s=started,
            )
        finally:
            lanes.close()


def json_values(value):
    """Match the lists/tuples in serialized dataset and checkpoint contracts."""
    return json.loads(json.dumps(value))


if __name__ == "__main__":
    main()
