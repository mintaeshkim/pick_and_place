"""Add issued-command history to existing demos, preserving their trajectories and actions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from so101.demos import DemoDataset, add_command_history
from so101.goal_env import SO101_GOAL_SPEC, SO101GoalEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-replay", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    source = DemoDataset.load(args.input)
    dataset = DemoDataset(tuple(add_command_history(episode) for episode in source.episodes))
    for episode in dataset.episodes:
        episode.validate(SO101_GOAL_SPEC)

    maximum_error = 0.0
    if args.verify_replay:
        env = SO101GoalEnv()
        try:
            for index, episode in enumerate(dataset.episodes):
                if episode.metadata["source"] != "sim":
                    raise ValueError("real recordings cannot be verified by simulation replay")
                observation, _ = env.reset(seed=episode.metadata["seed"])
                observations = [observation["observation"]]
                for step, action in enumerate(episode.actions):
                    observation, reward, terminated, _, _ = env.step(action)
                    observations.append(observation["observation"])
                    np.testing.assert_allclose(
                        observation["achieved_goal"], episode.achieved_goals[step + 1]
                    )
                    assert (
                        reward == episode.rewards[step] and terminated == episode.terminated[step]
                    )
                actual = np.asarray(observations)
                maximum_error = max(
                    maximum_error, float(np.max(np.abs(actual - episode.observations)))
                )
                np.testing.assert_allclose(actual, episode.observations, atol=2e-5)
                print(f"verified {index + 1}/{len(dataset.episodes)}", flush=True)
        finally:
            env.close()

    dataset.save(args.output)
    summary = {
        "source": str(args.input.resolve()),
        "source_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "output": str(args.output.resolve()),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "episodes": len(dataset.episodes),
        "observation_dim": SO101_GOAL_SPEC.observation_dim,
        "command_history_steps": 2,
        "command_order": "newest first; arm targets in degrees, gripper target in 0..100",
        "replay_verified": args.verify_replay,
        "maximum_observation_error": maximum_error if args.verify_replay else None,
    }
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
