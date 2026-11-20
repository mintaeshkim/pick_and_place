"""Export a visual actor and its deployment contract without critics or replay."""

import argparse
from pathlib import Path

from envs.so101_vision.policy import VisionJointPolicy


def export_policy(checkpoint: Path, output: Path) -> VisionJointPolicy:
    policy = VisionJointPolicy.from_checkpoint(checkpoint)
    policy.save(output)
    return policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    policy = export_policy(args.checkpoint, args.output)
    print(f"Exported step {policy.metadata['training_step']:,} to {args.output}")


if __name__ == "__main__":
    main()
