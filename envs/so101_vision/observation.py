"""RGB and joint observations shared by the simulator and the robot."""

from collections.abc import Mapping

import cv2
import numpy as np
from numpy.typing import NDArray

from envs.so101_state.config import COMMAND_HISTORY_STEPS, ControlConfig

CAMERAS = ("wrist", "external")
HEIGHT, WIDTH = 90, 160
RGB_SHAPE = (len(CAMERAS), 3, HEIGHT, WIDTH)
DEPTH_SHAPE = (1, HEIGHT, WIDTH)
DEPTH_MAX_MM = 2000
DEPTH_CONFIG = {
    "camera": "external",
    "aligned_to": "external_rgb",
    "shape": list(DEPTH_SHAPE),
    "unit": "mm",
    "dtype": "int16",
    "max_mm": DEPTH_MAX_MM,
    "invalid_mm": 0,
}
PROPRIO_DIM = 6 * (1 + COMMAND_HISTORY_STEPS)


def _center_crop(frame: NDArray) -> NDArray:
    height, width = frame.shape[:2]
    crop_width = min(width, round(height * WIDTH / HEIGHT))
    crop_height = min(height, round(width * HEIGHT / WIDTH))
    left, top = (width - crop_width) // 2, (height - crop_height) // 2
    return frame[top : top + crop_height, left : left + crop_width]


def resize_rgb(frame: NDArray) -> NDArray:
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("camera frames must be HWC RGB uint8")
    crop = _center_crop(frame)
    return cv2.resize(crop, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA).transpose(2, 0, 1)


def resize_depth(depth_m: NDArray) -> NDArray:
    """Encode RGB-aligned optical-axis depth in mm, preserving missing samples as zero."""
    if depth_m.ndim != 2 or not np.issubdtype(depth_m.dtype, np.floating):
        raise ValueError("external depth must be a 2D floating-point array in metres")
    depth = cv2.resize(
        _center_crop(depth_m), (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST_EXACT
    )
    depth[~np.isfinite(depth)] = 0
    return np.rint(1000 * np.clip(depth, 0, DEPTH_MAX_MM / 1000)).astype(np.int16)[None]


class VisionObservation:
    def __init__(self, control: ControlConfig):
        self.low = np.asarray((*control.joint_min_deg, control.gripper_min), dtype=np.float32)
        high = np.asarray((*control.joint_max_deg, control.gripper_max), dtype=np.float32)
        self.scale = 2.0 / (high - self.low)

    def __call__(
        self, frames: Mapping[str, NDArray], measured: NDArray, command_history: NDArray
    ) -> dict[str, NDArray]:
        joints = np.vstack((measured, command_history)).astype(np.float32)
        if joints.shape != (1 + COMMAND_HISTORY_STEPS, 6) or not np.isfinite(joints).all():
            raise ValueError("expected measured joints and two issued joint/gripper commands")
        observation = {
            "rgb": np.stack([resize_rgb(frames[camera]) for camera in CAMERAS]),
            "proprio": np.clip((joints - self.low) * self.scale - 1.0, -1, 1).ravel(),
        }
        if "external_depth" in frames:
            if frames["external_depth"].shape != frames["external"].shape[:2]:
                raise ValueError("depth must be aligned to the native external RGB image")
            observation["depth"] = resize_depth(frames["external_depth"])
        return observation
