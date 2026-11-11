"""RGB-D geometry for a known cube: color segmentation, visible square face, cube center."""

from dataclasses import dataclass

import cv2
import numpy as np

from envs.so101.config import VisionConfig
from envs.so101.contracts import CubeEstimate
from envs.so101.vision import CameraCalibration


def matrix(intrinsic):
    return np.array(
        [[intrinsic["fx"], 0, intrinsic["ppx"]], [0, intrinsic["fy"], intrinsic["ppy"]], [0, 0, 1]],
        dtype=np.float64,
    )


class RGBDGeometry:
    """Vectorized native depth -> RGB optical points/pixels, with verified D435i intrinsics."""

    def __init__(self, camera):
        self.camera = camera
        for kind in ("color", "depth"):
            if np.any(camera[f"{kind}_intrinsic"]["coefficients"]):
                raise ValueError(
                    "nonzero factory distortion requires SDK projection; it is not ignored"
                )
        depth = camera["depth_intrinsic"]
        y, x = np.indices((depth["height"], depth["width"]), dtype=np.float32)
        self.rays = np.column_stack(
            (
                (x.ravel() - depth["ppx"]) / depth["fx"],
                (y.ravel() - depth["ppy"]) / depth["fy"],
                np.ones(x.size),
            )
        )
        self.rays = self.rays.astype(np.float32)
        extrinsic = camera["depth_to_color"]
        self.rotation = np.array(extrinsic["rotation_column_major"], dtype=np.float32).reshape(
            3, 3, order="F"
        )
        self.translation = np.array(extrinsic["translation_m"], dtype=np.float32)

    def project(self, raw_depth):
        expected = self.camera["depth_intrinsic"]
        if raw_depth.shape != (expected["height"], expected["width"]):
            raise ValueError("depth resolution differs from factory calibration")
        z = raw_depth.ravel().astype(np.float32) * self.camera["depth_scale_m"]
        valid = np.isfinite(z) & (z > 0)
        points = (self.rays[valid] * z[valid, None]) @ self.rotation.T + self.translation
        valid = points[:, 2] > 0
        points = points[valid]
        color = self.camera["color_intrinsic"]
        pixels = np.rint(
            points[:, :2] / points[:, 2:3] * [color["fx"], color["fy"]]
            + [color["ppx"], color["ppy"]]
        ).astype(np.int32)
        inside = (
            (pixels[:, 0] >= 0)
            & (pixels[:, 0] < color["width"])
            & (pixels[:, 1] >= 0)
            & (pixels[:, 1] < color["height"])
        )
        return points[inside], pixels[inside]


@dataclass(frozen=True)
class RGBDResult:
    cube: CubeEstimate
    reason: str
    face_size_m: tuple[float, float] = (0.0, 0.0)
    plane_rms_m: float | None = None
    points: int = 0


def square_face(points, camera_position, side, plane_tolerance=0.0025, size_tolerance=0.006):
    """Fit a visible square face, including arbitrary cube rotation; reject incomplete faces."""
    if len(points) < 12:
        return None
    if len(points) > 1000:
        points = points[np.linspace(0, len(points) - 1, 1000).astype(int)]
    samples = np.random.default_rng(0).integers(len(points), size=(64, 3))
    triples = points[samples]
    normals = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    good = lengths > 1e-8
    if not good.any():
        return None
    normals = normals[good] / lengths[good, None]
    offsets = -np.sum(normals * triples[good, 0], axis=1)
    distances = np.abs(points @ normals.T + offsets)
    inliers = distances[:, np.argmax((distances < plane_tolerance).sum(axis=0))] < plane_tolerance
    if inliers.sum() < 12:
        return None
    face = points[inliers]
    mean = face.mean(axis=0)
    _, singular, basis = np.linalg.svd(face - mean, full_matrices=False)
    if singular[1] < 1e-5:
        return None
    local = ((face - mean) @ basis[:2].T).astype(np.float32)
    (u, v), (width, height), _ = cv2.minAreaRect(local)
    if max(abs(width - side), abs(height - side)) > size_tolerance:
        return None
    normal = basis[2]
    if np.dot(normal, mean - camera_position) < 0:
        normal = -normal
    face_center = mean + np.array([u, v]) @ basis[:2]
    center = face_center + side / 2 * normal
    rms = float(np.sqrt(np.mean(((face - mean) @ normal) ** 2)))
    return center, (float(width), float(height)), rms, len(face)


class RGBDCubeEstimator:
    def __init__(self, camera, calibration: CameraCalibration, cube_size_m=0.0318):
        if not np.isfinite(cube_size_m) or cube_size_m <= 0:
            raise ValueError("cube side must be finite and positive")
        self.geometry, self.calibration, self.side = RGBDGeometry(camera), calibration, cube_size_m
        pose = calibration.camera_to_world
        if (
            not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1)
        ):
            raise ValueError("camera-to-table transform must be finite and rigid")
        self.config = VisionConfig(cube_size_m=cube_size_m)
        self.depth_origin = pose[:3, :3] @ self.geometry.translation + pose[:3, 3]

    def estimate(self, rgb, raw_depth):
        expected = self.geometry.camera["color_intrinsic"]
        if rgb.shape != (expected["height"], expected["width"], 3):
            raise ValueError("RGB resolution differs from factory calibration")
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        cfg = self.config
        mask = cv2.inRange(hsv, (0, cfg.saturation_min, cfg.value_min), (10, 255, 255))
        mask |= cv2.inRange(hsv, (170, cfg.saturation_min, cfg.value_min), (179, 255, 255))
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        missing = CubeEstimate(np.zeros(3), False, 0.0)
        candidates = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= cfg.min_area_px]
        if not candidates:
            return RGBDResult(missing, "no red component")
        points, pixels = self.geometry.project(raw_depth)
        membership = labels[pixels[:, 1], pixels[:, 0]]
        pose = self.calibration.camera_to_world
        for label in sorted(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True):
            selected = points[membership == label] @ pose[:3, :3].T + pose[:3, 3]
            fit = square_face(selected, self.depth_origin, self.side)
            if fit is not None:
                center, size, rms, used = fit
                return RGBDResult(CubeEstimate(center, True, 1.0), "ok", size, rms, used)
        return RGBDResult(missing, "no complete square face with valid depth")
