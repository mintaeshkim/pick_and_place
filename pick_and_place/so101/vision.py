"""RGB-only cube pose estimation shared by simulation and the real camera."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from pick_and_place.so101.config import VisionConfig
from pick_and_place.so101.contracts import CubeEstimate


@dataclass(frozen=True, slots=True)
class CameraCalibration:
    intrinsic: NDArray
    camera_to_world: NDArray
    distortion: NDArray = field(default_factory=lambda: np.zeros(5))
    image_size: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if np.asarray(self.intrinsic).shape != (3, 3):
            raise ValueError("intrinsic must have shape (3, 3)")
        if np.asarray(self.camera_to_world).shape != (4, 4):
            raise ValueError("camera_to_world must have shape (4, 4)")
        object.__setattr__(self, "intrinsic", np.asarray(self.intrinsic, dtype=np.float64))
        object.__setattr__(
            self, "camera_to_world", np.asarray(self.camera_to_world, dtype=np.float64)
        )
        object.__setattr__(self, "distortion", np.asarray(self.distortion, dtype=np.float64))

    def save(self, path: str | Path) -> None:
        payload = {
            "schema_version": 1,
            "intrinsic": self.intrinsic.tolist(),
            "camera_to_table": self.camera_to_world.tolist(),
            "distortion": self.distortion.tolist(),
            "image_size": self.image_size,
        }
        Path(path).write_text(json.dumps(payload, indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "CameraCalibration":
        payload = json.loads(Path(path).read_text())
        image_size = tuple(payload["image_size"]) if payload.get("image_size") else None
        return cls(
            payload["intrinsic"],
            payload["camera_to_table"],
            payload["distortion"],
            image_size,
        )


class ColorCubeEstimator:
    """Estimate a fixed-orientation 3 cm red cube using color and apparent width."""

    def __init__(self, config: VisionConfig | None = None):
        self.config = config or VisionConfig()

    def _projected_box(self, center_world: NDArray, calibration: CameraCalibration) -> NDArray:
        half = self.config.cube_size_m / 2
        corners = np.array(
            [
                center_world + [x, y, z]
                for x in (-half, half)
                for y in (-half, half)
                for z in (-half, half)
            ]
        )
        world_to_camera = np.linalg.inv(calibration.camera_to_world)
        camera = (world_to_camera @ np.column_stack((corners, np.ones(8))).T).T[:, :3]
        pixels = (calibration.intrinsic @ camera.T).T
        pixels = pixels[:, :2] / pixels[:, 2:3]
        return np.array(
            [pixels[:, 0].min(), pixels[:, 0].max(), pixels[:, 1].min(), pixels[:, 1].max()]
        )

    def _fit_center(
        self, observed_box: NDArray, initial_center: NDArray, calibration: CameraCalibration
    ) -> NDArray:
        center = initial_center.astype(np.float64)
        epsilon = 1e-4
        for _ in range(12):
            residual = self._projected_box(center, calibration) - observed_box
            jacobian = np.column_stack(
                [
                    (
                        self._projected_box(center + np.eye(3)[axis] * epsilon, calibration)
                        - self._projected_box(center - np.eye(3)[axis] * epsilon, calibration)
                    )
                    / (2 * epsilon)
                    for axis in range(3)
                ]
            )
            update = np.linalg.lstsq(jacobian, residual, rcond=None)[0]
            center -= np.clip(update, -0.05, 0.05)
            if np.linalg.norm(update) < 1e-5:
                break
        return center

    def _fit_on_table(
        self, observed_box: NDArray, initial_center: NDArray, calibration: CameraCalibration
    ) -> NDArray:
        center = initial_center.astype(np.float64)
        center[2] = self.config.cube_size_m / 2
        epsilon = 1e-4
        for _ in range(8):
            residual = self._projected_box(center, calibration) - observed_box
            jacobian = np.column_stack(
                [
                    (
                        self._projected_box(center + np.eye(3)[axis] * epsilon, calibration)
                        - self._projected_box(center - np.eye(3)[axis] * epsilon, calibration)
                    )
                    / (2 * epsilon)
                    for axis in range(2)
                ]
            )
            update = np.linalg.lstsq(jacobian, residual, rcond=None)[0]
            center[:2] -= np.clip(update, -0.05, 0.05)
            if np.linalg.norm(update) < 1e-5:
                break
        return center

    def estimate(self, rgb: NDArray, calibration: CameraCalibration) -> CubeEstimate:
        if calibration.image_size and (rgb.shape[1], rgb.shape[0]) != calibration.image_size:
            raise ValueError(
                f"image size {(rgb.shape[1], rgb.shape[0])} does not match calibration "
                f"{calibration.image_size}"
            )
        if np.any(calibration.distortion):
            rgb = cv2.undistort(rgb, calibration.intrinsic, calibration.distortion)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        cfg = self.config
        lower_red = cv2.inRange(
            hsv,
            (cfg.red_hue_low[0], cfg.saturation_min, cfg.value_min),
            (cfg.red_hue_low[1], 255, 255),
        )
        upper_red = cv2.inRange(
            hsv,
            (cfg.red_hue_high[0], cfg.saturation_min, cfg.value_min),
            (cfg.red_hue_high[1], 255, 255),
        )
        mask = cv2.morphologyEx(lower_red | upper_red, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return CubeEstimate(np.zeros(3), False, 0.0)

        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        x, y, width, height = cv2.boundingRect(contour)
        if area < cfg.min_area_px or min(width, height) < 2:
            return CubeEstimate(np.zeros(3), False, 0.0)

        k = np.asarray(calibration.intrinsic)
        depth = k[0, 0] * cfg.cube_size_m / width
        pixel = np.array([x + width / 2, y + height / 2, 1.0])
        point_camera = depth * np.linalg.inv(k) @ pixel
        point_world = np.asarray(calibration.camera_to_world) @ np.append(point_camera, 1.0)
        observed_box = np.array([x, x + width, y, y + height], dtype=np.float64)
        center_world = self._fit_center(observed_box, point_world[:3], calibration)
        if center_world[2] < cfg.cube_size_m:
            center_world = self._fit_on_table(observed_box, center_world, calibration)
        confidence = min(1.0, area / (5.0 * cfg.min_area_px))
        return CubeEstimate(center_world, True, confidence)
