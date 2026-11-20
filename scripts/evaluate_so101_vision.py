"""Evaluate a visual checkpoint with its saved DR and render contract; optionally save RGB videos."""

import argparse
import json
from pathlib import Path

import torch

from envs.so101_vision.evaluation import evaluate_policy
from envs.so101_vision.policy import VisionJointPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--policy", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1_000_000)
    parser.add_argument("--record-seeds", type=int, nargs="*", default=[])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    policy = (
        VisionJointPolicy.from_checkpoint(args.checkpoint, args.device)
        if args.checkpoint
        else VisionJointPolicy.load(args.policy, args.device)
    )
    report = evaluate_policy(policy, args.output, args.episodes, args.seed, args.record_seeds)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
