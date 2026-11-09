"""Train state-based SAC+HER with direct joint deltas and position actuators."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from agent.sac import SACAgent, SACConfig
from agent.training import GoalTrainingConfig, train_goal_agent
from so101.demos import DemoDataset
from so101.goal_env import SO101_CONTROL, SO101_GOAL_SPEC, SO101_TASK, SO101GoalEnv
from so101.warm_start import evaluate_bc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--demos", type=Path)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--source", choices=("oracle", "vision"), default="oracle")
    parser.add_argument("--eval-source", choices=("oracle", "vision"), default="oracle")
    parser.add_argument("--hidden-dims", nargs="+", type=int, default=(256, 256))
    parser.add_argument("--replay-capacity", type=int, default=1_000_000)
    parser.add_argument("--future-k", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--random-steps", type=int)
    parser.add_argument("--update-after", type=int, default=1_000)
    parser.add_argument("--updates-per-step", type=int, default=1)
    parser.add_argument("--checkpoint-interval", type=int, default=100_000)
    parser.add_argument("--evaluation-interval", type=int, default=50_000)
    parser.add_argument("--evaluation-episodes", type=int, default=100)
    parser.add_argument("--bc-updates", type=int, default=10_000)
    parser.add_argument("--bc-action-epsilon", type=float, default=1e-3)
    parser.add_argument("--bc-evaluation-episodes", type=int, default=20)
    parser.add_argument("--bc-min-lift-rate", type=float, default=0.8)
    parser.add_argument("--demo-her-updates", type=int, default=10_000)
    parser.add_argument("--demo-fraction-start", type=float, default=0.5)
    parser.add_argument("--demo-fraction-end", type=float, default=0.1)
    parser.add_argument("--demo-fraction-decay-steps", type=int, default=250_000)
    args = parser.parse_args()

    dataset = DemoDataset.load(args.demos) if args.demos else None
    if dataset:
        for episode in dataset.episodes:
            episode.validate(SO101_GOAL_SPEC)
    random_steps = (
        args.random_steps if args.random_steps is not None else (0 if dataset else 10_000)
    )

    existing_run = any(
        (args.run_dir / name).exists()
        for name in ("run_config.json", "pretraining.csv", "progress.csv")
    )
    if existing_run and args.resume is None:
        raise FileExistsError(f"run already exists; pass --resume: {args.run_dir}")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    env = SO101GoalEnv(observation_source=args.source)
    evaluation_env = SO101GoalEnv(observation_source=args.eval_source)
    world = env.base.world
    (args.run_dir / "run_config.json").write_text(
        json.dumps(
            {
                "environment": "SO101GoalEnv",
                "action_mode": "joint_delta_measured+absolute_gripper",
                "actuator": "mujoco_position",
                "actuator_parameters": {
                    "kp": world.model.actuator_gainprm[world.actuators, 0].tolist(),
                    "kv": (-world.model.actuator_biasprm[world.actuators, 2]).tolist(),
                    "force_range_nm": world.model.actuator_forcerange[world.actuators].tolist(),
                },
                "control_config": asdict(SO101_CONTROL),
                "task_config": asdict(SO101_TASK),
                "goal_spec": asdict(SO101_GOAL_SPEC),
                **{
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()
                },
            },
            indent=2,
        )
        + "\n"
    )

    torch.manual_seed(args.seed)
    agent = SACAgent(
        SO101_GOAL_SPEC.state_dim,
        SO101_GOAL_SPEC.action_dim,
        SACConfig(hidden_dims=tuple(args.hidden_dims), bc_action_epsilon=args.bc_action_epsilon),
        args.device,
    )
    config = GoalTrainingConfig(
        total_steps=args.steps,
        replay_capacity=args.replay_capacity,
        future_k=args.future_k,
        batch_size=args.batch_size,
        random_steps=random_steps,
        update_after=args.update_after,
        updates_per_step=args.updates_per_step,
        checkpoint_interval=args.checkpoint_interval,
        evaluation_interval=args.evaluation_interval,
        evaluation_episodes=args.evaluation_episodes,
        bc_updates=args.bc_updates if dataset else 0,
        demo_her_updates=args.demo_her_updates if dataset else 0,
        demo_fraction_start=args.demo_fraction_start if dataset else 0.0,
        demo_fraction_end=args.demo_fraction_end if dataset else 0.0,
        demo_fraction_decay_steps=args.demo_fraction_decay_steps,
        seed=args.seed,
    )

    def validate_bc(agent, normalizer):
        training_seeds = (
            [
                int(episode.metadata["seed"])
                for episode in dataset.episodes
                if episode.metadata.get("source") == "sim" and "seed" in episode.metadata
            ]
            if dataset
            else []
        )
        return evaluate_bc(
            evaluation_env,
            agent,
            normalizer,
            training_seeds,
            seed=args.seed + 2_000_000,
            episodes=args.bc_evaluation_episodes,
            min_lift_rate=args.bc_min_lift_rate,
        )

    try:
        checkpoint = train_goal_agent(
            env,
            evaluation_env,
            agent,
            SO101_GOAL_SPEC,
            args.run_dir,
            config,
            args.resume,
            dataset.goal_episodes if dataset else (),
            validate_bc=validate_bc,
        )
        print(f"Saved {checkpoint}")
    finally:
        env.close()
        evaluation_env.close()


if __name__ == "__main__":
    main()
