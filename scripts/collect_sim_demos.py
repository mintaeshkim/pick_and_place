"""Collect verified scripted SO-101 pick-and-place demonstrations."""

import argparse
import json
from pathlib import Path

from so101.demos import DemoDataset, ScriptedDemonstrator
from so101.goal_env import SO101_COMMAND_CONTROL, SO101_CONTROL, SO101GoalEnv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-attempts", type=int, default=1000)
    parser.add_argument("--command-relative", action="store_true")
    args = parser.parse_args()

    env = SO101GoalEnv(control=SO101_COMMAND_CONTROL if args.command_relative else SO101_CONTROL)
    demonstrator = ScriptedDemonstrator(env)
    episodes = []
    table_target = args.episodes // 2
    air_target = args.episodes - table_target
    failures: dict[str, int] = {}
    try:
        for attempt in range(args.max_attempts):
            episode = demonstrator.collect(args.seed + attempt)
            if episode is None:
                reason = demonstrator.failure_reason
                failures[reason] = failures.get(reason, 0) + 1
                continue
            table_count = sum(item.metadata["table_goal"] for item in episodes)
            air_count = len(episodes) - table_count
            if (episode.metadata["table_goal"] and table_count >= table_target) or (
                not episode.metadata["table_goal"] and air_count >= air_target
            ):
                continue
            episodes.append(episode)
            metadata = episode.metadata
            print(
                f"collected {len(episodes)}/{args.episodes} "
                f"seed={metadata['seed']} error={metadata['final_error_m']:.4f}"
            )
            if len(episodes) == args.episodes:
                break
    finally:
        env.close()

    if len(episodes) != args.episodes:
        raise RuntimeError(f"collected only {len(episodes)} successful demos")
    dataset = DemoDataset(tuple(episodes))
    dataset.save(args.output)
    summary = {
        "episodes": len(episodes),
        "table_goals": sum(episode.metadata["table_goal"] for episode in episodes),
        "air_goals": sum(not episode.metadata["table_goal"] for episode in episodes),
        "mean_final_error_m": sum(episode.metadata["final_error_m"] for episode in episodes)
        / len(episodes),
        "failed_attempts": failures,
    }
    print(json.dumps(summary, indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
