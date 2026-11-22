"""Render and validate the recorded SO-101 green-frame demonstrations."""

import argparse
from pathlib import Path

from envs.so101_vision.demos import replay_demos


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--visual-dr", action="store_true")
    parser.add_argument(
        "--external-depth", action="store_true", help="Also save depth aligned to external RGB"
    )
    args = parser.parse_args()
    report = replay_demos(
        args.source, args.output, visual_dr=args.visual_dr, external_depth=args.external_depth
    )
    print(
        f"Verified {report['successful_placements']}/{report['episodes']} placements "
        f"and {report['transitions']} RGB transitions in {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
