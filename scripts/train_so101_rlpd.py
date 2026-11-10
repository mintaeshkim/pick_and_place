"""Train GC-RLPD+HER from scratch using the existing SO-101 demonstrations."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch

from agent.rlpd import RLPDAgent, RLPDConfig
from agent.training import GoalTrainingConfig, train_goal_agent
from so101.demos import DemoDataset
from so101.goal_env import SO101_CONTROL, SO101_GOAL_SPEC, SO101_TASK, SO101GoalEnv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--demos", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--source", choices=("oracle", "vision"), default="oracle")
    parser.add_argument("--eval-source", choices=("oracle", "vision"), default="oracle")
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=(256, 256))
    parser.add_argument("--num-critics", type=int, default=10)
    parser.add_argument("--utd-ratio", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--random-steps", type=int, default=5_000)
    parser.add_argument("--replay-capacity", type=int, default=1_000_000)
    parser.add_argument("--checkpoint-interval", type=int, default=5_000)
    parser.add_argument("--evaluation-interval", type=int, default=5_000)
    parser.add_argument("--evaluation-episodes", type=int, default=100)
    args = parser.parse_args()

    dataset = DemoDataset.load(args.demos)
    for episode in dataset.episodes:
        episode.validate(SO101_GOAL_SPEC)
    if (args.run_dir / "run_config.json").exists() and args.resume is None:
        raise FileExistsError(f"run already exists; pass --resume: {args.run_dir}")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    agent_config = RLPDConfig(
        hidden_dims=tuple(args.hidden_dims), num_critics=args.num_critics, utd_ratio=args.utd_ratio
    )
    training_config = GoalTrainingConfig(
        total_steps=args.steps,
        replay_capacity=args.replay_capacity,
        batch_size=args.batch_size,
        random_steps=args.random_steps,
        update_after=args.random_steps,
        checkpoint_interval=args.checkpoint_interval,
        evaluation_interval=args.evaluation_interval,
        evaluation_episodes=args.evaluation_episodes,
        demo_fraction_start=0.5,
        demo_fraction_end=0.5,
        seed=args.seed,
    )
    env = SO101GoalEnv(observation_source=args.source)
    evaluation_env = SO101GoalEnv(observation_source=args.eval_source)
    try:
        world = env.base.world
        (args.run_dir / "run_config.json").write_text(
            json.dumps(
                {
                    "algorithm": "GC-RLPD+HER",
                    "environment": "SO101GoalEnv",
                    "action_mode": "joint_delta_measured+absolute_gripper",
                    "command_history_steps": len(env.encoder.command_history),
                    "actuator": "mujoco_position",
                    "actuator_parameters": {
                        "kp": world.model.actuator_gainprm[world.actuators, 0].tolist(),
                        "kv": (-world.model.actuator_biasprm[world.actuators, 2]).tolist(),
                        "force_range_nm": world.model.actuator_forcerange[world.actuators].tolist(),
                    },
                    "control_config": asdict(SO101_CONTROL),
                    "task_config": asdict(SO101_TASK),
                    "goal_spec": asdict(SO101_GOAL_SPEC),
                    "agent_config": asdict(agent_config),
                    "training_config": asdict(training_config),
                    "demonstrations": len(dataset.episodes),
                    "demo_sha256": hashlib.sha256(args.demos.read_bytes()).hexdigest(),
                    **{
                        key: str(value) if isinstance(value, Path) else value
                        for key, value in vars(args).items()
                    },
                },
                indent=2,
            )
            + "\n"
        )
        torch.set_num_threads(1)
        torch.manual_seed(args.seed)
        agent = RLPDAgent(
            SO101_GOAL_SPEC.state_dim, SO101_GOAL_SPEC.action_dim, agent_config, args.device
        )
        checkpoint = train_goal_agent(
            env,
            evaluation_env,
            agent,
            SO101_GOAL_SPEC,
            args.run_dir,
            training_config,
            args.resume,
            dataset.goal_episodes,
        )
        print(f"Saved {checkpoint}", flush=True)
    finally:
        env.close()
        evaluation_env.close()


if __name__ == "__main__":
    main()
