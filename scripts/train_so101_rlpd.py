"""Train GC-RLPD+HER from scratch using the existing SO-101 demonstrations."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from agent.rlpd import RLPDAgent, RLPDConfig
from agent.training import GoalTrainingConfig, train_goal_agent
from so101.demos import DemoDataset
from so101.goal_env import (
    SO101_COMMAND_CONTROL,
    SO101_CONTROL,
    SO101_GOAL_SPEC,
    SO101_TASK,
    SO101GoalEnv,
)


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
    parser.add_argument("--success-radius", type=float, default=0.025)
    parser.add_argument("--command-change-weight", type=float, default=0.05)
    parser.add_argument("--command-relative", action="store_true")
    args = parser.parse_args()

    goal_spec = replace(SO101_GOAL_SPEC, success_radius=args.success_radius)
    task = replace(SO101_TASK, success_radius_m=args.success_radius)
    control = SO101_COMMAND_CONTROL if args.command_relative else SO101_CONTROL
    control_metadata = json.loads(json.dumps(asdict(control)))
    if args.resume:
        previous = json.loads((args.resume.parent / "run_config.json").read_text())
        if previous.get("action_mode") != control.joint_action_mode or (
            args.command_relative and previous.get("control_config") != control_metadata
        ):
            parser.error("changed joint-command rule requires a fresh run, without --resume")
        if (
            previous["goal_spec"]["success_radius"] != args.success_radius
            or previous.get("reward_config", {}).get("command_change_weight", 0.0)
            != args.command_change_weight
        ):
            parser.error("changed reward or success radius requires a fresh run, without --resume")
    dataset = DemoDataset.load(args.demos)
    for episode in dataset.episodes:
        episode.validate(goal_spec)
        if episode.metadata.get("action_mode", SO101_CONTROL.joint_action_mode) != (
            control.joint_action_mode
        ) or (args.command_relative and episode.metadata.get("control_config") != control_metadata):
            parser.error("demonstrations must use the training run's joint-command rule")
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
    env = SO101GoalEnv(
        observation_source=args.source,
        task=task,
        control=control,
        command_change_weight=args.command_change_weight,
    )
    evaluation_env = SO101GoalEnv(
        observation_source=args.eval_source,
        task=task,
        control=control,
        command_change_weight=args.command_change_weight,
    )
    try:
        world = env.base.world
        (args.run_dir / "run_config.json").write_text(
            json.dumps(
                {
                    "algorithm": "GC-RLPD+HER",
                    "environment": "SO101GoalEnv",
                    "action_mode": control.joint_action_mode,
                    "command_history_steps": len(env.encoder.command_history),
                    "reward_config": {
                        "command_change_weight": args.command_change_weight,
                        "command_change_scale": env.command_change_scale.tolist(),
                        "definition": "goal_reward - weight * sum((issued_target_change / scale)**2)",
                    },
                    "actuator": "mujoco_position",
                    "actuator_parameters": {
                        "kp": world.model.actuator_gainprm[world.actuators, 0].tolist(),
                        "kv": (-world.model.actuator_biasprm[world.actuators, 2]).tolist(),
                        "force_range_nm": world.model.actuator_forcerange[world.actuators].tolist(),
                    },
                    "control_config": control_metadata,
                    "task_config": asdict(task),
                    "goal_spec": asdict(goal_spec),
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
        agent = RLPDAgent(goal_spec.state_dim, goal_spec.action_dim, agent_config, args.device)
        checkpoint = train_goal_agent(
            env,
            evaluation_env,
            agent,
            goal_spec,
            args.run_dir,
            training_config,
            args.resume,
            tuple(
                replace(
                    episode.goal_episode(),
                    reward_offsets=-env.command_change_cost(episode.observations[1:]),
                )
                for episode in dataset.episodes
            ),
        )
        print(f"Saved {checkpoint}", flush=True)
    finally:
        env.close()
        evaluation_env.close()


if __name__ == "__main__":
    main()
