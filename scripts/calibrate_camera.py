"""Solve camera intrinsics and camera-to-table extrinsics."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pick_and_place.so101.camera_calibration import calibrate_intrinsics, estimate_table_calibration


def load_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"could not read {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--intrinsics-dir", type=Path, required=True)
    parser.add_argument("--table-image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--columns", type=int, default=8)
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--square-size-m", type=float, required=True)
    parser.add_argument("--board-origin-x-m", type=float, required=True)
    parser.add_argument("--board-origin-y-m", type=float, required=True)
    parser.add_argument("--board-yaw-deg", type=float, default=0.0)
    args = parser.parse_args()

    image_paths = sorted(args.intrinsics_dir.glob("*.png"))
    intrinsics = calibrate_intrinsics(
        [load_rgb(path) for path in image_paths],
        (args.columns, args.rows),
        args.square_size_m,
    )
    calibration, table_error = estimate_table_calibration(
        load_rgb(args.table_image),
        intrinsics,
        (args.columns, args.rows),
        args.square_size_m,
        (args.board_origin_x_m, args.board_origin_y_m),
        args.board_yaw_deg,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    calibration.save(args.output)
    report = {
        "intrinsic_rms_error_px": intrinsics.rms_error_px,
        "intrinsic_mean_reprojection_error_px": intrinsics.mean_reprojection_error_px,
        "table_reprojection_error_px": table_error,
        "camera_position_table_m": calibration.camera_to_world[:3, 3].tolist(),
    }
    report_path = args.output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Saved {args.output} and {report_path}")


if __name__ == "__main__":
    main()
