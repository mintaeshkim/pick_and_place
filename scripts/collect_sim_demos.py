"""Collect verified scripted SO-101 pick-and-place demonstrations."""

import argparse
import json
from pathlib import Path

from envs.so101_state.config import TaskConfig
from envs.so101_state.demos import DemoDataset, ScriptedDemonstrator
from envs.so101_state.env import SO101_TASK, SO101GoalEnv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=("frame", "point"), default="frame")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-attempts", type=int, default=1000)
    args = parser.parse_args()

    env = SO101GoalEnv(task=TaskConfig() if args.task == "point" else SO101_TASK)
    demonstrator = ScriptedDemonstrator(env)
    episodes = []
    point_targets = {True: args.episodes // 2, False: args.episodes - args.episodes // 2}
    goal_counts = {True: 0, False: 0}
    failures: dict[str, int] = {}
    try:
        for attempt in range(args.max_attempts):
            episode = demonstrator.collect(args.seed + attempt)
            if episode is None:
                reason = demonstrator.failure_reason
                failures[reason] = failures.get(reason, 0) + 1
                continue
            metadata = episode.metadata
            table_goal = metadata["table_goal"]
            if args.task == "point" and goal_counts[table_goal] >= point_targets[table_goal]:
                continue
            episodes.append(episode)
            goal_counts[table_goal] += 1
            print(
                f"collected {len(episodes)}/{args.episodes} "
                f"seed={metadata['seed']} steps={len(episode.actions)} "
                f"error={metadata['final_error_m']:.4f}"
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
        "table_goals": goal_counts[True],
        "air_goals": goal_counts[False],
        "mean_episode_steps": sum(len(episode.actions) for episode in episodes) / len(episodes),
        "mean_final_error_m": sum(episode.metadata["final_error_m"] for episode in episodes)
        / len(episodes),
        "failed_attempts": failures,
    }
    print(json.dumps(summary, indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
