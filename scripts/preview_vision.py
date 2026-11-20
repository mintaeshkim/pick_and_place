"""Save wrist and external RGB previews from the SO-101 vision scene."""

import argparse
from pathlib import Path

import cv2

from envs.so101_vision.scene import RENDER_SIZES, make_scene, render_views


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    with make_scene() as scene:
        scene.reset(seed=args.seed)
        for name, rgb in render_views(scene, RENDER_SIZES).items():
            path = args.output / f"{name}.png"
            if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise OSError(f"could not save {path}")


if __name__ == "__main__":
    main()
