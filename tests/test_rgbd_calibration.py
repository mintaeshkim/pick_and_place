import argparse
import csv
import json

import cv2
import numpy as np
import pytest

from envs.so101.realsense import PROFILES
from envs.so101.rgbd import matrix
from scripts.rgbd_camera import calibrate, validate_camera


def board_image(pattern, intrinsic, square_m=0.0375):
    columns, rows = pattern
    checker = np.full(((rows + 1) * 40, (columns + 1) * 40), 255, dtype=np.uint8)
    for row in range(rows + 1):
        for column in range(columns + 1):
            if (row + column) % 2 == 0:
                checker[row * 40 : (row + 1) * 40, column * 40 : (column + 1) * 40] = 0
    corners = np.array(
        [
            [-square_m, -square_m, 0],
            [columns * square_m, -square_m, 0],
            [columns * square_m, rows * square_m, 0],
            [-square_m, rows * square_m, 0],
        ]
    )
    image_points = cv2.projectPoints(
        corners,
        np.array([0.3, -0.1, 0.08]),
        np.array([-0.1125, -0.1125, 0.62]),
        matrix(intrinsic),
        np.zeros(5),
    )[0]
    height, width = checker.shape
    source = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    homography = cv2.getPerspectiveTransform(source, image_points.reshape(-1, 2).astype(np.float32))
    rgb = cv2.warpPerspective(
        checker, homography, (intrinsic["width"], intrinsic["height"]), borderValue=127
    )
    return cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)


@pytest.mark.parametrize("pattern", [(7, 7), (8, 8)])
@pytest.mark.parametrize("board_frame", [False, True])
def test_factory_intrinsic_calibration_detects_board_size_and_generates_metric_truth(
    tmp_path, pattern, board_frame
):
    from test_rgbd import camera_model

    camera = camera_model() | {
        "serial_number": "software",
        "mode": "usb2-lowres",
        "profile": PROFILES["usb2-lowres"],
    }
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    image = board_image(pattern, camera["color_intrinsic"])
    np.savez(snapshot / "frame.npz", rgb=image, depth=np.zeros((270, 480), dtype=np.uint16))
    (snapshot / "frame.json").write_text(json.dumps({"camera": camera}))
    output = tmp_path / "calibration.json"
    args = argparse.Namespace(
        snapshot=snapshot,
        output=output,
        pattern=None,
        square_mm=37.5,
        cube_mm=31.8,
        board_frame=board_frame,
        origin_xy_m=[0.0, 0.0] if board_frame else [0.1, -0.1],
        yaw_deg=0.0,
        board_height_mm=0.0 if board_frame else 2.0,
        validation_heights_mm=[0.0, 50.0, 100.0],
    )
    calibrate(args)
    calibration = json.loads(output.read_text())
    assert calibration["checkerboard"]["inner_corners"] == list(pattern)
    assert calibration["reference_frame"] == ("checkerboard" if board_frame else "robot_table")
    assert calibration["reprojection_mean_px"] < 1
    assert calibration["cube_size_m"] == 0.0318
    assert calibration["depth_plane_check"] is None
    board = np.array(calibration["board_to_table"])
    height = args.board_height_mm / 1000
    np.testing.assert_allclose(board[:3, 3], [*args.origin_xy_m, height], atol=1e-6)
    assert np.linalg.det(board[:3, :3]) == pytest.approx(1)
    with output.with_suffix(".points.csv").open(newline="") as file:
        points = list(csv.DictReader(file))
    assert len(points) == 11
    assert float(points[0]["z_m"]) == pytest.approx(height + 0.0318 / 2)
    assert float(points[-1]["z_m"]) == pytest.approx(height + 0.1 + 0.0318 / 2)
    validate_camera(calibration, camera)
    changed = dict(camera, serial_number="another device")
    with pytest.raises(ValueError, match="serial_number"):
        validate_camera(calibration, changed)
