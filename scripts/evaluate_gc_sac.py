"""Evaluate an exported GC-SAC policy through the deployment-facing raw contract."""

import argparse
import json
from pathlib import Path

from pick_and_place.so101 import PickAndPlaceEnv
from pick_and_place.so101.config import TaskConfig
from pick_and_place.so101.evaluation import evaluate_policy, load_evaluation_tasks
from pick_and_place.so101.policy import SACPolicy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", choices=("vision", "oracle"), default="vision")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--height", type=int, default=120)
    parser.add_argument("--episode-seconds", type=float, default=10.0)
    parser.add_argument("--tasks", type=int, default=20)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--suite", type=Path, default=Path("configs/evaluation_tasks.json"))
    args = parser.parse_args()

    policy = SACPolicy.load(args.policy, args.device)
    env = PickAndPlaceEnv(
        task=TaskConfig(episode_seconds=args.episode_seconds),
        image_size=(args.height, args.width),
        observation_source=args.source,
        include_pixels=False,
    )
    try:
        report = evaluate_policy(
            env,
            policy,
            load_evaluation_tasks(args.suite)[: args.tasks],
            args.trials,
        )
        report.save(args.output)
        print(json.dumps(report.summary, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
