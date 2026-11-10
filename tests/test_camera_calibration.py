from pathlib import Path

import cv2
import numpy as np
import pytest

from envs.so101.camera_calibration import (
    calibrate_intrinsics,
    estimate_table_calibration,
    find_checkerboard,
    table_from_board,
)
from envs.so101.vision import CameraCalibration


def checkerboard_image(pattern: tuple[int, int], square: int = 50) -> np.ndarray:
    columns, rows = pattern[0] + 1, pattern[1] + 1
    image = np.full((rows * square, columns * square, 3), 255, dtype=np.uint8)
    for row in range(rows):
        for column in range(columns):
            if (row + column) % 2 == 0:
                image[
                    row * square : (row + 1) * square,
                    column * square : (column + 1) * square,
                ] = 0
    return image


def warped_checkerboards(pattern: tuple[int, int]) -> list[np.ndarray]:
    board = checkerboard_image(pattern)
    height, width = board.shape[:2]
    source = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    quads = [
        [[100, 80], [540, 100], [520, 400], [120, 390]],
        [[80, 120], [500, 70], [550, 380], [130, 420]],
        [[140, 60], [560, 130], [500, 410], [90, 350]],
        [[70, 90], [510, 60], [570, 360], [100, 430]],
        [[120, 130], [550, 90], [530, 430], [80, 370]],
        [[90, 70], [520, 120], [560, 420], [130, 390]],
    ]
    images = []
    for quad in quads:
        transform = cv2.getPerspectiveTransform(source, np.float32(quad))
        images.append(
            cv2.warpPerspective(board, transform, (640, 480), borderValue=(127, 127, 127))
        )
    return images


def test_checkerboard_intrinsic_calibration() -> None:
    pattern = (8, 6)
    images = warped_checkerboards(pattern)

    assert find_checkerboard(images[0], pattern) is not None
    result = calibrate_intrinsics(images, pattern, 0.02)

    assert result.image_size == (640, 480)
    assert np.all(np.isfinite(result.intrinsic))
    assert result.mean_reprojection_error_px < 3.0

    calibration, reprojection_error = estimate_table_calibration(
        images[0], result, pattern, 0.02, (0.14, -0.08), 0
    )
    assert np.all(np.isfinite(calibration.camera_to_world))
    assert calibration.camera_to_world[2, 3] > 0
    assert reprojection_error < 15.0


def test_camera_calibration_round_trip(tmp_path: Path) -> None:
    calibration = CameraCalibration(
        np.eye(3), table_from_board((0.2, -0.1), 90), np.arange(5), (640, 480)
    )
    path = tmp_path / "camera.json"

    calibration.save(path)
    loaded = CameraCalibration.load(path)

    np.testing.assert_allclose(loaded.intrinsic, calibration.intrinsic)
    np.testing.assert_allclose(loaded.camera_to_world, calibration.camera_to_world)
    np.testing.assert_allclose(loaded.distortion, calibration.distortion)
    assert loaded.image_size == (640, 480)


def test_classic_detector_fallback_refines_low_resolution_colored_board(monkeypatch) -> None:
    pattern = (7, 7)
    image = checkerboard_image(pattern, square=12)
    image[np.all(image == 0, axis=2)] = (50, 145, 170)
    image = cv2.copyMakeBorder(image, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=(210, 210, 210))
    image = cv2.GaussianBlur(image, (3, 3), 0.6)
    monkeypatch.setattr(cv2, "findChessboardCornersSB", lambda *args, **kwargs: (False, None))

    corners = find_checkerboard(image, pattern)

    assert corners is not None
    assert corners.shape == (49, 2)
    expected = np.mgrid[:7, :7].T.reshape(-1, 2) * 12 + 31.5
    if np.linalg.norm(corners[0] - expected[0]) > np.linalg.norm(corners[-1] - expected[0]):
        corners = corners[::-1]
    np.testing.assert_allclose(corners, expected, atol=0.25)
    assert find_checkerboard(image, (8, 8)) is None


def test_table_from_board_keeps_a_right_handed_frame() -> None:
    for normal_sign in (-1, 1):
        transform = table_from_board((0.2, -0.1), 30, normal_sign)
        np.testing.assert_allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-12)
        assert np.linalg.det(transform[:3, :3]) == pytest.approx(1.0)
