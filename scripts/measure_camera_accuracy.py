"""Measure cube position error at known table-frame points."""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from pick_and_place.so101.camera import OpenCVCamera, parse_camera
from pick_and_place.so101.measurements import pose_error_summary
from pick_and_place.so101.vision import CameraCalibration, ColorCubeEstimator


def load_points(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        points = list(csv.DictReader(file))
    required = {"label", "x_m", "y_m", "z_m"}
    if not points or not required.issubset(points[0]):
        raise ValueError(f"points CSV must contain {sorted(required)}")
    return points


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", default="0")
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--points", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=15)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    calibration = CameraCalibration.load(args.calibration)
    estimator = ColorCubeEstimator()
    points = load_points(args.points)
    records = []
    expected, estimated = [], []
    image_dir = args.output.with_suffix("")
    image_dir.mkdir(parents=True, exist_ok=True)

    with OpenCVCamera(parse_camera(args.camera), args.width, args.height, args.fps) as camera:
        for point in points:
            truth = np.array([float(point[key]) for key in ("x_m", "y_m", "z_m")])
            input(f"Place cube center at {point['label']} {truth.tolist()}, then press Enter: ")
            estimates = []
            for frame_index in range(args.frames):
                image = camera.read()
                result = estimator.estimate(image, calibration)
                if result.detected:
                    estimates.append(result.position_m)
                if frame_index == 0:
                    cv2.imwrite(
                        str(image_dir / f"{point['label']}.png"),
                        cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                    )
                time.sleep(1 / args.fps)
            if len(estimates) < args.frames // 2:
                raise RuntimeError(f"cube was not reliably detected at {point['label']}")
            estimate = np.median(estimates, axis=0)
            expected.append(truth)
            estimated.append(estimate)
            records.append(
                {
                    "label": point["label"],
                    "expected_m": truth.tolist(),
                    "estimated_m": estimate.tolist(),
                    "error_m": float(np.linalg.norm(estimate - truth)),
                    "detections": len(estimates),
                }
            )
            print(records[-1])

    summary = pose_error_summary(np.asarray(expected), np.asarray(estimated))
    payload = {"summary": summary, "points": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
