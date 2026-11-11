"""Train the two-camera actor and state critics on SO-101 frame placement."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from agent.rlpd import RLPDAgent, RLPDConfig
from agent.training import GoalTrainingConfig, train_goal_agent
from envs.so101_vision.demos import load_demos
from envs.so101_vision.env import SO101VisionEnv
from envs.so101_vision.policy import VisionActor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demos", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--utd-ratio", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--random-steps", type=int, default=5_000)
    parser.add_argument("--replay-capacity", type=int, default=50_000)
    parser.add_argument("--checkpoint-interval", type=int, default=5_000)
    parser.add_argument("--evaluation-interval", type=int, default=10_000)
    parser.add_argument("--evaluation-episodes", type=int, default=100)
    args = parser.parse_args()

    agent_config = RLPDConfig(utd_ratio=args.utd_ratio)
    training = GoalTrainingConfig(
        total_steps=args.steps,
        replay_capacity=args.replay_capacity,
        future_k=0,
        batch_size=args.batch_size,
        random_steps=args.random_steps,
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
    with SO101VisionEnv() as env, SO101VisionEnv() as evaluation_env:
        demos, report = load_demos(args.demos, env)
        spec = env.goal_spec
        settings = {
            "algorithm": "asymmetric visual GC-RLPD",
            "num_envs": 1,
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
        if args.resume:
            previous = json.loads((args.resume.parent / "run_config.json").read_text())
            if any(previous.get(key) != value for key, value in settings.items()):
                parser.error(
                    "resume requires matching visual observations, demos, and run settings"
                )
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
        print(
            f"Training visual GC-RLPD on {agent.device} with 1 env, UTD {agent_config.utd_ratio}, "
            f"{len(demos)} demos, and {training.total_steps} total steps.",
            flush=True,
        )
        checkpoint = train_goal_agent(
            env, evaluation_env, agent, spec, args.run_dir, training, args.resume, demos
        )
        print(f"Saved {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
