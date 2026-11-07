"""Train online goal-conditioned SAC with a success-gated curriculum."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from so101_pick_place import HistoryEnv, NormalizedEnv, PickAndPlaceEnv, PolicyCodec
from so101_pick_place.config import CurriculumConfig, TaskConfig
from so101_pick_place.curriculum import CurriculumManager, default_curriculum
from so101_pick_place.evaluation import load_evaluation_tasks
from so101_pick_place.sac import SACAgent, SACConfig
from so101_pick_place.training import TrainingConfig, train


def automatic_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=automatic_device())
    parser.add_argument("--source", choices=("vision", "oracle"), default="vision")
    parser.add_argument("--eval-source", choices=("vision", "oracle"), default="vision")
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--height", type=int, default=120)
    parser.add_argument("--episode-seconds", type=float, default=30.0)
    parser.add_argument("--curriculum", choices=("adaptive", "fixed"), default="adaptive")
    parser.add_argument("--curriculum-min-episodes", type=int, default=100)
    parser.add_argument("--curriculum-window", type=int, default=100)
    parser.add_argument("--stage-weights", nargs=3, type=float, default=(0.5, 0.3, 0.2))
    parser.add_argument("--hidden-dims", nargs="+", type=int, default=(256, 256))
    parser.add_argument("--history", type=int, default=3)
    parser.add_argument("--replay-capacity", type=int, default=1_000_000)
    parser.add_argument("--success-replay-capacity", type=int, default=100_000)
    parser.add_argument("--success-batch-fraction", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--random-steps", type=int, default=50_000)
    parser.add_argument("--random-action-hold", type=int, default=30)
    parser.add_argument("--update-after", type=int, default=1_000)
    parser.add_argument("--updates-per-step", type=int, default=1)
    parser.add_argument("--checkpoint-interval", type=int, default=50_000)
    parser.add_argument("--evaluation-interval", type=int, default=50_000)
    parser.add_argument("--evaluation-tasks", type=int, default=5)
    parser.add_argument("--evaluation-trials", type=int, default=1)
    parser.add_argument(
        "--evaluation-suite",
        type=Path,
        default=Path("configs/evaluation_tasks.json"),
    )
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

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    task = TaskConfig(episode_seconds=args.episode_seconds)
    curriculum_manager = (
        CurriculumManager(default_curriculum(args.curriculum_min_episodes, args.curriculum_window))
        if args.curriculum == "adaptive"
        else None
    )
    curriculum = (
        curriculum_manager.phase.reset
        if curriculum_manager is not None
        else CurriculumConfig(stage_weights=tuple(args.stage_weights))
    )
    training_env = HistoryEnv(
        NormalizedEnv(
            PickAndPlaceEnv(
                task=task,
                curriculum=curriculum,
                image_size=(args.height, args.width),
                observation_source=args.source,
                include_pixels=False,
            )
        ),
        args.history,
    )
    evaluation_env = HistoryEnv(
        NormalizedEnv(
            PickAndPlaceEnv(
                task=task,
                image_size=(args.height, args.width),
                observation_source=args.eval_source,
                include_pixels=False,
            )
        ),
        args.history,
    )
    codec = PolicyCodec(task, training_env.unwrapped.control_config)
    agent = SACAgent(
        state_dim=training_env.observation_space["state"].shape[0],
        config=SACConfig(hidden_dims=tuple(args.hidden_dims)),
        device=args.device,
    )
    config = TrainingConfig(
        total_steps=args.steps,
        replay_capacity=args.replay_capacity,
        success_replay_capacity=args.success_replay_capacity,
        success_batch_fraction=args.success_batch_fraction,
        batch_size=args.batch_size,
        random_steps=args.random_steps,
        random_action_hold_steps=args.random_action_hold,
        update_after=args.update_after,
        updates_per_step=args.updates_per_step,
        checkpoint_interval=args.checkpoint_interval,
        evaluation_interval=args.evaluation_interval,
        evaluation_task_count=args.evaluation_tasks,
        evaluation_trials=args.evaluation_trials,
        seed=args.seed,
    )
    try:
        checkpoint = train(
            training_env,
            evaluation_env,
            agent,
            codec,
            load_evaluation_tasks(args.evaluation_suite),
            args.run_dir,
            config=config,
            resume=args.resume,
            curriculum=curriculum_manager,
        )
        print(f"Saved {checkpoint}")
    finally:
        training_env.close()
        evaluation_env.close()


if __name__ == "__main__":
    main()
