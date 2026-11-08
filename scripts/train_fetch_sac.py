"""Train the project's SAC+HER implementation on official FetchPickAndPlace-v4."""

import argparse
import json
from pathlib import Path

import torch

from so101_pick_place.fetch import FETCH_ACTION_DIM, FETCH_STATE_DIM, make_fetch_env
from so101_pick_place.fetch_training import FetchTrainingConfig, train_fetch
from so101_pick_place.sac import SACAgent, SACConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--hidden-dims", nargs="+", type=int, default=(256, 256))
    parser.add_argument("--replay-capacity", type=int, default=1_000_000)
    parser.add_argument("--future-k", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--random-steps", type=int, default=10_000)
    parser.add_argument("--update-after", type=int, default=1_000)
    parser.add_argument("--updates-per-step", type=int, default=1)
    parser.add_argument("--checkpoint-interval", type=int, default=100_000)
    parser.add_argument("--evaluation-interval", type=int, default=50_000)
    parser.add_argument("--evaluation-episodes", type=int, default=100)
    args = parser.parse_args()

    if (args.run_dir / "progress.csv").exists() and args.resume is None:
        raise FileExistsError(f"run already exists; pass --resume: {args.run_dir}")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    (args.run_dir / "run_config.json").write_text(
        json.dumps(
            {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            indent=2,
        )
        + "\n"
    )

    env, evaluation_env = make_fetch_env(), make_fetch_env()
    agent = SACAgent(
        FETCH_STATE_DIM,
        FETCH_ACTION_DIM,
        SACConfig(hidden_dims=tuple(args.hidden_dims)),
        args.device,
    )
    config = FetchTrainingConfig(
        total_steps=args.steps,
        replay_capacity=args.replay_capacity,
        future_k=args.future_k,
        batch_size=args.batch_size,
        random_steps=args.random_steps,
        update_after=args.update_after,
        updates_per_step=args.updates_per_step,
        checkpoint_interval=args.checkpoint_interval,
        evaluation_interval=args.evaluation_interval,
        evaluation_episodes=args.evaluation_episodes,
        seed=args.seed,
    )
    try:
        checkpoint = train_fetch(env, evaluation_env, agent, args.run_dir, config, args.resume)
        print(f"Saved {checkpoint}")
    finally:
        env.close()
        evaluation_env.close()


if __name__ == "__main__":
    main()
