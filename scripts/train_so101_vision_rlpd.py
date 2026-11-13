"""Train the two-camera actor and state critics on SO-101 frame placement."""

import argparse
import json
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import file_digest
from pathlib import Path

import gymnasium as gym
import torch

from agent.rlpd import RLPDAgent, RLPDConfig
from agent.training import GoalTrainingConfig, JumpStart, TeacherRegularization, train_goal_agent
from envs.so101_state.goal_policy import GoalJointPolicy
from envs.so101_vision.demos import load_demos
from envs.so101_vision.env import SO101VisionEnv
from envs.so101_vision.policy import VisionActor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demos", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--num-envs", type=int, help="Parallel RGB environments (default: 1)")
    parser.add_argument("--utd-ratio", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--random-steps", type=int, default=5_000)
    parser.add_argument("--replay-capacity", type=int, default=50_000)
    parser.add_argument("--checkpoint-interval", type=int, default=5_000)
    parser.add_argument("--evaluation-interval", type=int, default=10_000)
    parser.add_argument("--evaluation-episodes", type=int, default=100)
    parser.add_argument("--teacher-checkpoint", type=Path, help="Frozen state actor")
    parser.add_argument("--teacher-weight", type=float, default=0.0)
    parser.add_argument("--teacher-decay-start", type=int, default=0)
    parser.add_argument("--teacher-decay-end", type=int, help="Omit for a fixed teacher weight")
    parser.add_argument(
        "--jsrl", nargs=3, type=int, metavar=("GUIDE_STEPS", "DECAY_START", "DECAY_END"),
        help="Guide until first lift, then decrease the guide-step cap over this transition range",
    )
    args = parser.parse_args()
    regularization = args.teacher_weight or args.teacher_decay_start or args.teacher_decay_end is not None
    if args.teacher_checkpoint is None and (regularization or args.jsrl):
        parser.error("teacher regularization and JSRL require --teacher-checkpoint")
    if args.jsrl and regularization:
        parser.error("JSRL and teacher regularization are separate training modes")
    if args.teacher_checkpoint is not None and not args.jsrl and args.teacher_weight <= 0:
        parser.error("--teacher-checkpoint requires a positive --teacher-weight")
    if args.teacher_decay_start and args.teacher_decay_end is None:
        parser.error("--teacher-decay-start requires --teacher-decay-end")
    previous = json.loads((args.resume.parent / "run_config.json").read_text()) if args.resume else {}
    if args.num_envs is None:
        args.num_envs = previous.get("num_envs", 1)
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")
    if args.jsrl and args.num_envs < 2:
        parser.error("--jsrl requires --num-envs of at least 2")

    agent_config = RLPDConfig(utd_ratio=args.utd_ratio)
    training = GoalTrainingConfig(
        total_steps=args.steps,
        replay_capacity=args.replay_capacity,
        future_k=0,
        batch_size=args.batch_size,
        random_steps=0 if args.jsrl else args.random_steps,
        update_after=args.random_steps,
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
    with SO101VisionEnv() as env, SO101VisionEnv() as evaluation_env, ExitStack() as resources:
        demos, report = load_demos(args.demos, env)
        spec = env.goal_spec
        settings = {
            "algorithm": "asymmetric visual GC-RLPD",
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
        teacher = jump_start = None
        settings["teacher_regularization"] = None
        if args.teacher_checkpoint is not None:
            policy = GoalJointPolicy.load(args.teacher_checkpoint)
            contracts = {
                "goal_spec": policy.spec,
                "task_config": policy.task,
                "control_config": policy.control,
            }
            if any(json.loads(json.dumps(asdict(value))) != settings[key]
                   for key, value in contracts.items()):
                parser.error("teacher must match the visual task and control contract")
            policy.actor.to(args.device).requires_grad_(False)
            with args.teacher_checkpoint.open("rb") as stream:
                teacher_hash = file_digest(stream, "sha256").hexdigest()
            teacher_info = {
                "teacher_step": policy.metadata.get("training_step"),
                "sha256": teacher_hash,
            }
            if args.jsrl:
                jump_start = JumpStart(policy.action_batch, *args.jsrl)
                settings["jsrl"] = {
                    **teacher_info,
                    "guide_steps": jump_start.guide_steps,
                    "decay_start": jump_start.decay_start,
                    "decay_end": jump_start.decay_end,
                }
            else:
                teacher = TeacherRegularization(
                    policy.action_batch, args.teacher_weight, args.teacher_decay_start, args.teacher_decay_end
                )
                settings["teacher_regularization"] = {
                    **teacher_info,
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
                    "demos": str(args.demos),
                    "demonstrations": len(demos),
                    "demo_source_sha256": report["source_sha256"],
                    "training_config": asdict(training),
                    "teacher_checkpoint": str(args.teacher_checkpoint) if args.teacher_checkpoint else None,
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
            actor=VisionActor(spec.action_dim, agent_config),
        )
        training_env = env
        if args.num_envs > 1:
            training_env = gym.vector.AsyncVectorEnv(
                [SO101VisionEnv] * args.num_envs,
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
        if jump_start is not None:
            print(
                "JSRL handoff at first lift; guide cap decays from "
                f"{jump_start.guide_steps} to 0 steps over transitions "
                f"{jump_start.decay_start}–{jump_start.decay_end}.",
                flush=True,
            )
        checkpoint = train_goal_agent(
            training_env, evaluation_env, agent, spec, args.run_dir, training, args.resume, demos,
            teacher=teacher, jump_start=jump_start,
        )
        print(f"Saved {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
