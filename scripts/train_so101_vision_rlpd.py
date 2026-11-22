"""Train the two-camera actor and state critics on SO-101 frame placement."""

import argparse
import json
import time
from contextlib import ExitStack
from dataclasses import asdict, replace
from functools import partial
from hashlib import file_digest
from pathlib import Path

import gymnasium as gym
import torch

from agent.rlpd import DEFAULT_UTD_RATIO, RLPDAgent, RLPDConfig
from agent.training import (
    GoalTrainingConfig,
    TeacherRegularization,
    train_goal_agent,
)
from envs.so101_state.config import DEFAULT_NUM_ENVS, TaskConfig
from envs.so101_state.demos import DemoDataset
from envs.so101_state.env import SO101_TASK
from envs.so101_state.goal_policy import GoalJointPolicy
from envs.so101_state.randomization import ACTUATOR_DR_RANGES, DYNAMICS_DR_RANGES
from envs.so101_state.simulation import DEFAULT_SCENE
from envs.so101_vision.demos import load_demos
from envs.so101_vision.env import SO101VisionEnv
from envs.so101_vision.observation import DEPTH_CONFIG
from envs.so101_vision.policy import VisionActor
from envs.so101_vision.randomization import VISUAL_DR_RANGES
from envs.so101_vision.scene import LEGACY_RENDER_CONFIG, saved_camera_geometry


def main() -> None:
    started_at = time.time()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demos", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--visual-dr", action="store_true")
    parser.add_argument(
        "--external-depth", action="store_true", help="Include depth aligned to external RGB"
    )
    parser.add_argument(
        "--dynamics-dr", action="store_true", help="Randomize cube mass and friction"
    )
    parser.add_argument("--actuator-dr", action="store_true", help="Randomize position servo gains")
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument(
        "--num-envs", type=int, help=f"Parallel RGB environments (default: {DEFAULT_NUM_ENVS})"
    )
    parser.add_argument(
        "--utd-ratio",
        type=int,
        help=f"Critic updates per transition (default: {DEFAULT_UTD_RATIO})",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--random-steps", type=int, default=5_000)
    parser.add_argument("--update-after", type=int, help="Defaults to --random-steps")
    parser.add_argument("--replay-capacity", type=int, default=50_000)
    parser.add_argument("--checkpoint-interval", type=int, default=5_000)
    parser.add_argument("--evaluation-interval", type=int, default=10_000)
    parser.add_argument("--evaluation-episodes", type=int, default=100)
    parser.add_argument("--teacher-checkpoint", type=Path, help="Frozen state actor")
    parser.add_argument("--teacher-weight", type=float, default=0.0)
    parser.add_argument("--teacher-decay-start", type=int, default=0)
    parser.add_argument("--teacher-decay-end", type=int, help="Omit for a fixed teacher weight")
    args = parser.parse_args()
    regularization = (
        args.teacher_weight or args.teacher_decay_start or args.teacher_decay_end is not None
    )
    if args.teacher_checkpoint is None and regularization:
        parser.error("teacher regularization requires --teacher-checkpoint")
    if args.teacher_checkpoint is not None and args.teacher_weight <= 0:
        parser.error("--teacher-checkpoint requires a positive --teacher-weight")
    if args.teacher_decay_start and args.teacher_decay_end is None:
        parser.error("--teacher-decay-start requires --teacher-decay-end")
    previous = (
        json.loads((args.resume.parent / "run_config.json").read_text()) if args.resume else {}
    )
    if args.utd_ratio is None:
        args.utd_ratio = previous.get("agent_config", {}).get("utd_ratio", DEFAULT_UTD_RATIO)
    started_at = previous.get("started_at_unix_s", started_at)
    task = SO101_TASK
    external_height = None
    if args.resume:
        task = TaskConfig(**previous["task_config"])
        previous["task_config"] = asdict(task)
        previous["camera_geometry"] = saved_camera_geometry(previous["camera_geometry"])
        external_height = previous["camera_geometry"]["external"]["height_m"]
    previous.setdefault("scene", DEFAULT_SCENE)
    previous.setdefault("render_config", LEGACY_RENDER_CONFIG)
    previous.setdefault("visual_dr", None)
    previous.setdefault("external_depth", None)
    previous.setdefault("dynamics_dr", None)
    previous.setdefault("actuator_dr", None)
    previous.setdefault("latency_dr", None)
    previous.setdefault("num_envs", 1 if args.resume else DEFAULT_NUM_ENVS)
    if args.num_envs is None:
        args.num_envs = previous["num_envs"]
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")

    agent_config = RLPDConfig(utd_ratio=args.utd_ratio)
    training = GoalTrainingConfig(
        total_steps=args.steps,
        replay_capacity=args.replay_capacity,
        future_k=0,
        batch_size=args.batch_size,
        random_steps=args.random_steps,
        update_after=args.random_steps if args.update_after is None else args.update_after,
        checkpoint_interval=args.checkpoint_interval,
        evaluation_interval=args.evaluation_interval,
        evaluation_episodes=args.evaluation_episodes,
        seed=args.seed,
    )
    config_path = args.run_dir / "run_config.json"
    if config_path.exists() and args.resume is None:
        raise FileExistsError(f"run already exists: {args.run_dir}")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    external_depth = args.external_depth or previous["external_depth"] is not None
    visual_dr = previous["visual_dr"] or (VISUAL_DR_RANGES if args.visual_dr else None)
    make_env = partial(
        SO101VisionEnv,
        task=task,
        external_camera_height_m=external_height,
        control=DemoDataset.load(args.demos / "state.npz").control_config,
        visual_dr=visual_dr or False,
        external_depth=external_depth,
        dynamics_dr=args.dynamics_dr,
        actuator_dr=args.actuator_dr,
    )
    with make_env() as env, make_env() as evaluation_env, ExitStack() as resources:
        demos, report = load_demos(args.demos, env)
        spec = env.goal_spec
        settings = {
            "algorithm": "asymmetric visual GC-RLPD",
            "scene": DEFAULT_SCENE,
            "camera_geometry": env.camera_geometry,
            "render_config": env.render_config,
            "visual_dr": visual_dr,
            "external_depth": DEPTH_CONFIG if external_depth else None,
            "dynamics_dr": (
                {**DYNAMICS_DR_RANGES, "nominal_cube_mass_kg": env.dynamics.nominal_mass}
                if env.dynamics is not None
                else None
            ),
            "actuator_dr": (
                {
                    **ACTUATOR_DR_RANGES,
                    "nominal_kp": env.actuation.nominal_kp.tolist(),
                    "nominal_kd": env.actuation.nominal_kd.tolist(),
                }
                if env.actuation is not None
                else None
            ),
            "latency_dr": None,
            "num_envs": args.num_envs,
            "agent_config": asdict(agent_config),
            "goal_spec": asdict(spec),
            "task_config": asdict(env.task),
            "control_config": asdict(env.control_config),
            "action_mode": env.control_config.joint_action_mode,
            "command_change_weight": env.command_change_weight,
            "demo_files": report["files"],
            "camera_order": report["camera_order"],
            "rgb_shape": report["rgb_shape"],
            "proprio_dim": report["proprio_dim"],
            "seed": args.seed,
        }
        settings = json.loads(json.dumps(settings))
        teacher = None
        settings["teacher_regularization"] = None
        if args.teacher_checkpoint is not None:
            policy = GoalJointPolicy.load(args.teacher_checkpoint)
            contracts = {
                "goal_spec": policy.spec,
                # A changed reset yaw does not change the teacher's observation, action or goal.
                "task_config": replace(
                    policy.task, initial_yaw_range_deg=env.task.initial_yaw_range_deg
                ),
                "control_config": policy.control,
            }
            if any(
                json.loads(json.dumps(asdict(value))) != settings[key]
                for key, value in contracts.items()
            ):
                parser.error("teacher must match the visual task and control contract")
            policy.actor.to(args.device).requires_grad_(False)
            teacher = TeacherRegularization(
                policy.action_batch,
                args.teacher_weight,
                args.teacher_decay_start,
                args.teacher_decay_end,
            )
            with args.teacher_checkpoint.open("rb") as stream:
                teacher_hash = file_digest(stream, "sha256").hexdigest()
            settings["teacher_regularization"] = {
                "teacher_step": policy.metadata.get("training_step"),
                "sha256": teacher_hash,
                "initial_weight": teacher.initial_weight,
                "decay_start": teacher.start_step,
                "decay_end": teacher.end_step,
            }
        if args.resume and any(previous.get(key) != value for key, value in settings.items()):
            parser.error("resume requires matching visual observations, demos, and run settings")
        args.run_dir.mkdir(parents=True, exist_ok=True)
        config_path.write_text(
            json.dumps(
                {
                    **settings,
                    "device": args.device,
                    "replay_storage": "cuda" if torch.device(args.device).type == "cuda" else "cpu",
                    "started_at_unix_s": started_at,
                    "demos": str(args.demos),
                    "demonstrations": len(demos),
                    "demo_source_sha256": report["source_sha256"],
                    "training_config": asdict(training),
                    "teacher_checkpoint": str(args.teacher_checkpoint)
                    if args.teacher_checkpoint
                    else None,
                },
                indent=2,
            )
            + "\n"
        )
        agent = RLPDAgent(
            spec.state_dim,
            spec.action_dim,
            agent_config,
            args.device,
            actor=VisionActor(spec.action_dim, agent_config, external_depth=external_depth),
        )
        training_env = env
        if args.num_envs > 1:
            training_env = gym.vector.AsyncVectorEnv(
                [make_env] * args.num_envs,
                context="spawn",
                autoreset_mode="Disabled",
                copy=False,
            )
            resources.callback(training_env.close)
        print(
            f"Training visual GC-RLPD on {agent.device} with {args.num_envs} env(s), "
            f"UTD {agent_config.utd_ratio}, "
            f"{len(demos)} demos, and {training.total_steps} total steps.",
            flush=True,
        )
        if teacher is not None:
            schedule = (
                "fixed"
                if teacher.end_step is None
                else f"linear decay over steps {teacher.start_step}–{teacher.end_step}"
            )
            print(f"Teacher actor loss weight {teacher.initial_weight:g} ({schedule}).", flush=True)
        checkpoint = train_goal_agent(
            training_env,
            evaluation_env,
            agent,
            spec,
            args.run_dir,
            training,
            args.resume,
            demos,
            teacher=teacher,
            started_at_unix_s=started_at,
        )
        print(f"Saved {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
