"""Capture checkerboard images without moving the robot."""

import argparse
from pathlib import Path

import cv2

from pick_and_place.so101.camera import OpenCVCamera, parse_camera
from pick_and_place.so101.camera_calibration import find_checkerboard


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", default="0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=15)
    parser.add_argument("--columns", type=int, default=8, help="inner checkerboard corners")
    parser.add_argument("--rows", type=int, default=6, help="inner checkerboard corners")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    pattern = (args.columns, args.rows)
    with OpenCVCamera(parse_camera(args.camera), args.width, args.height, args.fps) as camera:
        captured = 0
        while captured < args.count:
            input(f"Place the checkerboard in pose {captured + 1}/{args.count}, then press Enter: ")
            for _ in range(5):
                image = camera.read()
            corners = find_checkerboard(image, pattern)
            if corners is None:
                print("Checkerboard not found; adjust it and retry.")
                continue
            destination = args.output / f"checkerboard_{captured:03d}.png"
            cv2.imwrite(str(destination), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            print(f"Saved {destination}")
            captured += 1


if __name__ == "__main__":
    main()
