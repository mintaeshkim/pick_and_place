"""Capture, calibrate, and measure one RGB-D cube estimator without robot motion."""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from envs.so101.camera_calibration import (
    IntrinsicCalibration,
    checkerboard_points,
    estimate_table_calibration,
    find_checkerboard,
)
from envs.so101.realsense import PROFILES, RealSenseRGBD, save_snapshot
from envs.so101.rgbd import RGBDCubeEstimator, RGBDGeometry, matrix
from envs.so101.rgbd_measurement import measure, summarize
from envs.so101.vision import CameraCalibration


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def empty_directory(path):
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise FileExistsError(f"output directory is not empty: {path}")


def detect_board(rgb, patterns=((8, 8), (7, 7))):
    for pattern in patterns:
        corners = find_checkerboard(rgb, pattern)
        if corners is not None:
            return pattern, corners
    raise ValueError("checkerboard not found; capture the entire board in the working view")


def board_overlay(rgb, pattern, corners):
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.drawChessboardCorners(image, pattern, corners.reshape(-1, 1, 2), True)
    origin, along_x, along_y = (tuple(np.rint(corners[i]).astype(int)) for i in (0, 1, pattern[0]))
    cv2.circle(image, origin, 5, (0, 0, 255), 2)
    cv2.arrowedLine(image, origin, along_x, (0, 0, 255), 2)
    cv2.arrowedLine(image, origin, along_y, (0, 255, 0), 2)
    cv2.putText(
        image,
        "corner 0; red=board X, green=board Y",
        (5, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        (0, 0, 255),
        1,
    )
    return image


def validation_points(payload, heights_mm):
    columns, rows = payload["checkerboard"]["inner_corners"]
    transform = np.array(payload["board_to_table"])
    square = payload["checkerboard"]["square_size_m"]
    xy = [
        (c, r) for r in (0, (rows - 1) // 2, rows - 1) for c in (0, (columns - 1) // 2, columns - 1)
    ]
    points = []
    for height in heights_mm:
        indices = xy if height == 0 else [((columns - 1) // 2, (rows - 1) // 2)]
        for column, row in indices:
            position = (transform @ [column * square, row * square, 0, 1])[:3]
            position[2] += height / 1000 + payload["cube_size_m"] / 2
            points.append(
                {
                    "label": f"corner_c{column}_r{row}_spacer{height:g}mm",
                    **{f"{axis}_m": float(v) for axis, v in zip("xyz", position, strict=True)},
                }
            )
    return points


def calibrate(args):
    source = json.loads((args.snapshot / "frame.json").read_text())
    camera = source["camera"]
    with np.load(args.snapshot / "frame.npz", allow_pickle=False) as data:
        rgb = data["rgb"]
        raw_depth = data["depth"]
    patterns = [tuple(args.pattern)] if args.pattern else [(8, 8), (7, 7)]
    pattern, corners = detect_board(rgb, patterns)
    width, height = camera["profile"]["color"][:2]
    if rgb.shape != (height, width, 3):
        raise ValueError("snapshot dimensions disagree with its factory calibration")
    distortion = np.array(camera["color_intrinsic"]["coefficients"])
    if np.any(distortion):
        raise ValueError("nonzero factory distortion requires SDK-aware calibration")
    intrinsic = IntrinsicCalibration(
        matrix(camera["color_intrinsic"]), distortion, (width, height), 0.0, 0.0
    )
    calibration, error = estimate_table_calibration(
        rgb, intrinsic, pattern, args.square_mm / 1000, tuple(args.origin_xy_m), args.yaw_deg
    )
    calibration.camera_to_world[2, 3] += args.board_height_mm / 1000
    if error > 1.0:
        raise ValueError(f"checkerboard reprojection error {error:.3f} px exceeds 1 px")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "reference_frame": "checkerboard" if args.board_frame else "robot_table",
        "camera": camera,
        "intrinsic": intrinsic.intrinsic.tolist(),
        "distortion": distortion.tolist(),
        "image_size": [width, height],
        "camera_to_table": calibration.camera_to_world.tolist(),
        "cube_size_m": args.cube_mm / 1000,
        "checkerboard": {
            "inner_corners": list(pattern),
            "square_size_m": args.square_mm / 1000,
            "origin_xy_m": args.origin_xy_m,
            "yaw_deg": args.yaw_deg,
            "height_m": args.board_height_mm / 1000,
        },
        "reprojection_mean_px": error,
        "intrinsics_source": "factory; not refitted",
        "source_snapshot": str(args.snapshot.resolve()),
    }
    ok, rotation, translation = cv2.solvePnP(
        checkerboard_points(*pattern, args.square_mm / 1000),
        corners,
        intrinsic.intrinsic,
        distortion,
    )
    if not ok:
        raise RuntimeError("board pose could not be recovered")
    board_to_camera = np.eye(4)
    board_to_camera[:3, :3] = cv2.Rodrigues(rotation)[0]
    board_to_camera[:3, 3] = translation[:, 0]
    payload["board_to_table"] = (calibration.camera_to_world @ board_to_camera).tolist()
    cloud, pixels = RGBDGeometry(camera).project(raw_depth)
    region = np.zeros((height, width), dtype=np.uint8)
    hull = np.rint(cv2.convexHull(corners).reshape(-1, 2)).astype(np.int32)
    cv2.fillConvexPoly(region, hull, 1)
    board_cloud = cloud[region[pixels[:, 1], pixels[:, 0]] > 0]
    if len(board_cloud) >= 20:
        world_z = (
            board_cloud @ calibration.camera_to_world[:3, :3].T + calibration.camera_to_world[:3, 3]
        )[:, 2]
        error_z = world_z - args.board_height_mm / 1000
        payload["depth_plane_check"] = {
            "points": len(board_cloud),
            "bias_z_m": float(np.median(error_z)),
            "absolute_z_error_p95_m": float(np.percentile(np.abs(error_z), 95)),
        }
    else:
        payload["depth_plane_check"] = None
    payload["truth_note"] = (
        "Validation points assume manual cube-center alignment to printed corners and independently known spacer heights."
    )
    overlay = board_overlay(rgb, pattern, corners)
    overlay_path = args.output.with_suffix(".png")
    if not cv2.imwrite(str(overlay_path), overlay):
        raise OSError(overlay_path)
    save_json(args.output, payload)
    points = validation_points(payload, args.validation_heights_mm)
    points_path = args.output.with_suffix(".points.csv")
    with points_path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["label", "x_m", "y_m", "z_m"])
        writer.writeheader()
        writer.writerows(points)
    print(
        json.dumps(
            {
                "inner_corners": pattern,
                "reference_frame": payload["reference_frame"],
                "reprojection_mean_px": error,
                "calibration": str(args.output),
                "origin_overlay": str(overlay_path),
                "validation_points": str(points_path),
            },
            indent=2,
        )
    )


def validate_camera(calibration, actual):
    expected = calibration["camera"]
    for key in ("serial_number", "profile"):
        if expected[key] != actual[key]:
            raise ValueError(f"camera {key} differs from the calibration")
    for kind in ("color", "depth"):
        if not np.allclose(
            matrix(expected[f"{kind}_intrinsic"]), matrix(actual[f"{kind}_intrinsic"])
        ):
            raise ValueError("camera factory intrinsics changed; recalibrate")
    for key in ("rotation_column_major", "translation_m"):
        if not np.allclose(expected["depth_to_color"][key], actual["depth_to_color"][key]):
            raise ValueError("depth/RGB factory extrinsics changed; recalibrate")


def measurement(args):
    calibration_data = json.loads(args.calibration.read_text())
    calibration = CameraCalibration.load(args.calibration)
    expected = calibration_data["camera"]
    points = [{"label": "benchmark"}]
    if args.command == "accuracy":
        with args.points.open(newline="") as file:
            points = list(csv.DictReader(file))
        if not points or not {"label", "x_m", "y_m", "z_m"} <= points[0].keys():
            raise ValueError(
                "points CSV needs label,x_m,y_m,z_m with independently measured cube centers"
            )
        for point in points:
            point["truth"] = np.array([float(point[f"{axis}_m"]) for axis in "xyz"])
            if not np.isfinite(point["truth"]).all():
                raise ValueError("ground-truth coordinates must be finite")
    empty_directory(args.output)
    session = {
        "schema_version": 1,
        "status": "running",
        "command": args.command,
        "hz": 25,
        "seconds_per_point": args.seconds,
        "calibration": calibration_data,
        "points": [],
        "latency_note": "SDK global/exposure ages are estimates, not independently verified optical latency.",
    }
    session_path = args.output / "session.json"
    save_json(session_path, session)
    try:
        with RealSenseRGBD(expected["serial_number"], expected["mode"]) as camera:
            validate_camera(calibration_data, camera.metadata)
            session["camera"] = camera.metadata
            estimator = RGBDCubeEstimator(
                camera.metadata, calibration, calibration_data["cube_size_m"]
            )
            for index, point in enumerate(points):
                truth = point.get("truth")
                if truth is not None:
                    input(
                        f"Place cube CENTER at {point['label']} {truth.tolist()} m, then press Enter: "
                    )
                else:
                    print(
                        "Keep the cube visible; starting the 25 Hz coordinate benchmark.",
                        flush=True,
                    )
                folder = args.output / f"point_{index:03d}"
                folder.mkdir()
                rows, last = [], None
                started = time.perf_counter()
                try:
                    with (folder / "observations.csv").open("x", newline="", buffering=1) as file:
                        writer = None
                        for row, frame, result in measure(
                            camera, estimator, args.seconds, truth=truth
                        ):
                            if writer is None:
                                writer = csv.DictWriter(file, fieldnames=list(row))
                                writer.writeheader()
                            writer.writerow(row)
                            rows.append(row)
                            last = frame
                finally:
                    elapsed = min(args.seconds, time.perf_counter() - started)
                    report = summarize(rows, max(elapsed, 1e-9))
                    session["points"].append(
                        {
                            "label": point["label"],
                            "elapsed_s": elapsed,
                            "truth_m": truth.tolist() if truth is not None else None,
                            "summary": report,
                        }
                    )
                    if last is not None:
                        save_snapshot(folder, last, camera.metadata)
                    save_json(session_path, session)
                print(json.dumps(report, indent=2), flush=True)
        session["status"] = "completed"
    except BaseException as error:
        session["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        session["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        save_json(session_path, session)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    capture = sub.add_parser(
        "capture", help="capture a paired native RGB-D snapshot and factory metadata"
    )
    capture.add_argument("--serial", required=True)
    capture.add_argument("--mode", choices=PROFILES, default="usb2-lowres")
    capture.add_argument("--output", type=Path, required=True)
    calibration = sub.add_parser(
        "calibrate", help="offline camera-to-table calibration from a checkerboard snapshot"
    )
    calibration.add_argument("--snapshot", type=Path, required=True)
    calibration.add_argument("--output", type=Path, required=True)
    calibration.add_argument(
        "--pattern", type=int, nargs=2, help="inner corners; default tries 8x8, then 7x7"
    )
    calibration.add_argument("--square-mm", type=float, default=37.5)
    calibration.add_argument("--cube-mm", type=float, default=31.8)
    calibration.add_argument(
        "--board-frame",
        action="store_true",
        help="use corner 0 and the board plane as the reference frame",
    )
    calibration.add_argument(
        "--origin-xy-m",
        type=float,
        nargs=2,
        help="physical table coordinates of the marked first INNER corner",
    )
    calibration.add_argument("--yaw-deg", type=float, default=0)
    calibration.add_argument("--board-height-mm", type=float, default=0)
    calibration.add_argument(
        "--validation-heights-mm",
        nargs="+",
        type=float,
        default=[0.0],
        help="known spacer heights; default creates nine tabletop points",
    )
    for name, seconds in (("benchmark", 30.0), ("accuracy", 2.0)):
        command = sub.add_parser(name)
        command.add_argument("--calibration", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--seconds", type=float, default=seconds)
        if name == "accuracy":
            command.add_argument("--points", type=Path, required=True)
    args = parser.parse_args()
    if hasattr(args, "seconds") and (not np.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds must be finite and positive")
    if args.command == "capture":
        empty_directory(args.output)
        with RealSenseRGBD(args.serial, args.mode) as camera:
            sample = camera.read()
            save_snapshot(args.output, sample, camera.metadata)
        try:
            pattern, corners = detect_board(sample.rgb)
            if not cv2.imwrite(
                str(args.output / "checkerboard.png"), board_overlay(sample.rgb, pattern, corners)
            ):
                raise OSError("could not save checkerboard overlay")
            print(
                f"Detected INNER corners: {pattern}; inspect checkerboard.png and marked corner 0"
            )
        except ValueError as error:
            print(str(error))
        print(f"Saved {args.output}; RGB/depth skew {sample.skew_ms:.3f} ms ({sample.pair_clock})")
    elif args.command == "calibrate":
        if args.board_frame:
            if args.origin_xy_m is not None or args.yaw_deg != 0 or args.board_height_mm != 0:
                parser.error("--board-frame defines its own zero origin, yaw, and height")
            args.origin_xy_m = [0.0, 0.0]
        elif args.origin_xy_m is None:
            parser.error("provide --origin-xy-m for robot coordinates, or use --board-frame")
        if (
            not np.isfinite(
                [
                    args.square_mm,
                    args.cube_mm,
                    args.yaw_deg,
                    args.board_height_mm,
                    *args.origin_xy_m,
                    *args.validation_heights_mm,
                ]
            ).all()
            or min(args.square_mm, args.cube_mm) <= 0
            or min(args.validation_heights_mm) < 0
        ):
            parser.error(
                "board/cube dimensions and pose must be finite, with positive side lengths"
            )
        calibrate(args)
    else:
        measurement(args)


if __name__ == "__main__":
    main()
