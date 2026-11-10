"""Checkerboard calibration from camera pixels into the SO-101 table frame."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from envs.so101.vision import CameraCalibration


@dataclass(frozen=True, slots=True)
class IntrinsicCalibration:
    intrinsic: NDArray
    distortion: NDArray
    image_size: tuple[int, int]
    rms_error_px: float
    mean_reprojection_error_px: float


def checkerboard_points(columns: int, rows: int, square_size_m: float) -> NDArray:
    points = np.zeros((columns * rows, 3), dtype=np.float32)
    points[:, :2] = np.mgrid[:columns, :rows].T.reshape(-1, 2) * square_size_m
    return points


def find_checkerboard(rgb: NDArray, pattern: tuple[int, int]) -> NDArray | None:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    found, corners = cv2.findChessboardCornersSB(
        gray,
        pattern,
        flags=cv2.CALIB_CB_NORMALIZE_IMAGE,
    )
    if not found:
        found, corners = cv2.findChessboardCorners(
            gray, pattern, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if found:
            corners = cv2.cornerSubPix(
                gray,
                corners,
                (3, 3),
                (-1, -1),
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
            )
    return corners.reshape(-1, 2).astype(np.float32) if found else None


def calibrate_intrinsics(
    images: list[NDArray],
    pattern: tuple[int, int],
    square_size_m: float,
) -> IntrinsicCalibration:
    if len(images) < 5:
        raise ValueError("at least five checkerboard images are required")
    image_size = (images[0].shape[1], images[0].shape[0])
    image_points = []
    for image in images:
        if (image.shape[1], image.shape[0]) != image_size:
            raise ValueError("all calibration images must have the same resolution")
        corners = find_checkerboard(image, pattern)
        if corners is not None:
            image_points.append(corners)
    if len(image_points) < 5:
        raise ValueError("checkerboard was detected in fewer than five images")

    object_points = checkerboard_points(*pattern, square_size_m)
    objects = [object_points] * len(image_points)
    rms, intrinsic, distortion, rotations, translations = cv2.calibrateCamera(
        objects,
        image_points,
        image_size,
        None,
        None,
    )
    errors = []
    for observed, rotation, translation in zip(image_points, rotations, translations, strict=True):
        projected, _ = cv2.projectPoints(
            object_points, rotation, translation, intrinsic, distortion
        )
        errors.append(np.linalg.norm(observed - projected[:, 0], axis=1).mean())
    return IntrinsicCalibration(
        intrinsic,
        distortion.ravel(),
        image_size,
        float(rms),
        float(np.mean(errors)),
    )


def table_from_board(
    origin_xy_m: tuple[float, float], yaw_deg: float, normal_sign: float = 1.0
) -> NDArray:
    yaw = np.deg2rad(yaw_deg)
    transform = np.eye(4)
    transform[:3, :3] = [
        [np.cos(yaw), -normal_sign * np.sin(yaw), 0],
        [np.sin(yaw), normal_sign * np.cos(yaw), 0],
        [0, 0, normal_sign],
    ]
    transform[:2, 3] = origin_xy_m
    return transform


def estimate_table_calibration(
    table_image: NDArray,
    intrinsics: IntrinsicCalibration,
    pattern: tuple[int, int],
    square_size_m: float,
    board_origin_xy_m: tuple[float, float],
    board_yaw_deg: float,
) -> tuple[CameraCalibration, float]:
    corners = find_checkerboard(table_image, pattern)
    if corners is None:
        raise ValueError("checkerboard was not detected in the table image")
    object_points = checkerboard_points(*pattern, square_size_m)
    ok, rotation, translation = cv2.solvePnP(
        object_points,
        corners,
        intrinsics.intrinsic,
        intrinsics.distortion,
    )
    if not ok:
        raise RuntimeError("checkerboard pose estimation failed")

    board_to_camera = np.eye(4)
    board_to_camera[:3, :3] = cv2.Rodrigues(rotation)[0]
    board_to_camera[:3, 3] = translation[:, 0]
    camera_to_board = np.linalg.inv(board_to_camera)
    normal_sign = 1.0 if camera_to_board[2, 3] >= 0 else -1.0
    camera_to_table = (
        table_from_board(board_origin_xy_m, board_yaw_deg, normal_sign) @ camera_to_board
    )
    if camera_to_table[2, 3] <= 0:
        raise ValueError("estimated camera must be above the table")
    projected, _ = cv2.projectPoints(
        object_points,
        rotation,
        translation,
        intrinsics.intrinsic,
        intrinsics.distortion,
    )
    reprojection = float(np.linalg.norm(corners - projected[:, 0], axis=1).mean())
    return (
        CameraCalibration(
            intrinsics.intrinsic,
            camera_to_table,
            intrinsics.distortion,
            intrinsics.image_size,
        ),
        reprojection,
    )
