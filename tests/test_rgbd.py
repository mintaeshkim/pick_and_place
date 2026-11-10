"""Metric geometry and timing checks; synthetic scenes are not hardware measurements."""

from types import SimpleNamespace

import numpy as np
import pytest

from envs.so101.contracts import CubeEstimate
from envs.so101.realsense import Packet, RealSenseRGBD, RGBDFrame
from envs.so101.rgbd import RGBDCubeEstimator, RGBDGeometry, RGBDResult, square_face
from envs.so101.rgbd_measurement import measure, packet_timing, summarize
from envs.so101.vision import CameraCalibration


def camera_model():
    def intrinsic(width, height, focal):
        return {
            "width": width,
            "height": height,
            "fx": focal,
            "fy": focal,
            "ppx": width / 2,
            "ppy": height / 2,
            "coefficients": [0.0] * 5,
        }

    return {
        "color_intrinsic": intrinsic(424, 240, 304),
        "depth_intrinsic": intrinsic(480, 270, 243),
        "depth_scale_m": 0.001,
        "depth_to_color": {
            "rotation_column_major": np.eye(3).ravel(order="F").tolist(),
            "translation_m": [0.015, 0.0, 0.0],
        },
    }


def render_cube(camera, center, rotation=None, side=0.0318):
    """Ray-box intersection in RGB optical coordinates, with native depth/RGB viewports."""
    rotation = np.eye(3) if rotation is None else rotation

    def intersect(intrinsic, origin, directions_rotation):
        y, x = np.indices((intrinsic["height"], intrinsic["width"]))
        rays = np.stack(
            (
                (x - intrinsic["ppx"]) / intrinsic["fx"],
                (y - intrinsic["ppy"]) / intrinsic["fy"],
                np.ones(x.shape),
            ),
            axis=-1,
        )
        directions = rays @ directions_rotation.T @ rotation
        local_origin = (origin - center) @ rotation
        with np.errstate(divide="ignore", invalid="ignore"):
            first = (-side / 2 - local_origin) / directions
            second = (side / 2 - local_origin) / directions
        near = np.minimum(first, second).max(axis=-1)
        far = np.maximum(first, second).min(axis=-1)
        return near, (near > 0) & (far >= near)

    _, visible = intersect(camera["color_intrinsic"], np.zeros(3), np.eye(3))
    color = np.zeros((*visible.shape, 3), dtype=np.uint8)
    color[visible] = [255, 0, 0]
    extrinsic = camera["depth_to_color"]
    rotation_depth = np.array(extrinsic["rotation_column_major"]).reshape(3, 3, order="F")
    depth, visible_depth = intersect(
        camera["depth_intrinsic"], np.array(extrinsic["translation_m"]), rotation_depth
    )
    depth = np.where(visible_depth, depth, 1.5)
    return color, np.rint(depth / camera["depth_scale_m"]).astype(np.uint16)


@pytest.mark.parametrize("center", [np.array([0.0, 0.0, 0.45]), np.array([0.03, 0.02, 0.6])])
def test_rgbd_recovers_cube_center_including_surface_to_center_correction(center):
    camera = camera_model()
    rgb, depth = render_cube(camera, center)
    estimate = RGBDCubeEstimator(camera, CameraCalibration(np.eye(3), np.eye(4))).estimate(
        rgb, depth
    )
    assert estimate.cube.detected, estimate.reason
    np.testing.assert_allclose(estimate.cube.position_m, center, atol=0.003)
    assert abs(estimate.cube.position_m[2] - (center[2] - 0.0318 / 2)) > 0.01


def test_visible_face_fit_handles_cube_rotation_and_rejects_partial_face():
    import cv2

    side = 0.0318
    x, y = np.meshgrid(np.linspace(-side / 2, side / 2, 20), np.linspace(-side / 2, side / 2, 20))
    face = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -side / 2)))
    rotation = cv2.Rodrigues(np.array([0.3, 0.4, 0.1]))[0]
    center = np.array([0.1, 0.02, 0.5])
    face = face @ rotation.T + center
    rng = np.random.default_rng(4)
    face += rng.normal(0, 0.0003, face.shape)
    result = square_face(face, np.zeros(3), side)
    assert result is not None
    np.testing.assert_allclose(result[0], center, atol=0.002)
    partial = np.column_stack((x.ravel() / 2, y.ravel(), np.full(x.size, 0.5)))
    assert square_face(partial, np.zeros(3), side) is None


def test_rgbd_reports_missing_cube_and_invalid_depth_without_fabricating_coordinates():
    camera = camera_model()
    rgb, depth = render_cube(camera, np.array([0.0, 0.0, 0.5]))
    estimator = RGBDCubeEstimator(camera, CameraCalibration(np.eye(3), np.eye(4)))
    assert not estimator.estimate(rgb, np.zeros_like(depth)).cube.detected
    assert not estimator.estimate(np.zeros_like(rgb), depth).cube.detected
    camera["depth_intrinsic"]["coefficients"][0] = 0.1
    with pytest.raises(ValueError, match="distortion"):
        RGBDGeometry(camera)


def test_pipeline_25_hz_counts_only_new_valid_xyz_and_exposes_slow_processing():
    class Clock:
        ns = 10_000_000_000

        def __call__(self):
            return self.ns

        def sleep(self, seconds):
            self.ns += round(seconds * 1e9)

    clock = Clock()

    class Camera:
        counter = 0

        def read(self, **kwargs):
            self.counter += 1
            packet = Packet(None, self.counter, clock() / 1e6, "hardware_clock", clock(), None, {})
            return RGBDFrame(
                np.zeros((2, 2, 3)), np.zeros((2, 2)), packet, packet, 0.0, "host callbacks"
            )

    class Estimator:
        seconds = 0.005

        def estimate(self, rgb, depth):
            clock.sleep(self.seconds)
            return RGBDResult(CubeEstimate(np.array([0.2, 0, 0.0159]), True, 1.0), "ok")

    def run(estimator):
        return [
            row
            for row, _, _ in measure(
                Camera(),
                estimator,
                1.0,
                clock=clock,
                wall_clock=clock,
                sleep=clock.sleep,
                truth=np.array([0.2, 0, 0.0159]),
            )
        ]

    estimator = Estimator()
    report = summarize(run(estimator), 1.0)
    assert report["tick_hz"] == 25
    assert report["fresh_valid_xyz_hz"] == 25
    assert report["deadline_misses"] == 0
    assert report["processing_ms"]["p95"] == 5
    assert report["accuracy"]["error_m"]["p95"] < 1e-7
    estimator.seconds = 0.06
    report = summarize(run(estimator), 1.0)
    assert report["fresh_valid_xyz_hz"] < 25
    assert report["skipped_slots"] > 0
    assert report["deadline_misses"] > 0


def test_packet_ages_do_not_subtract_device_clock_from_host_clock():
    packet = Packet(None, 1, 1234.0, "hardware_clock", 1_000_000, None, {})
    result = packet_timing(packet, 3_000_000, 2_000_000_000, "color")
    assert result["color_callback_age_ms"] == 2
    assert result["color_sdk_age_estimate_ms"] is None
    assert result["color_exposure_age_estimate_ms"] is None


def test_exposure_clock_wrap_and_pairing_use_the_exposure_midpoint():
    camera = RealSenseRGBD("software")
    camera.rs = SimpleNamespace(
        frame_metadata_value=SimpleNamespace(
            frame_timestamp="frame_timestamp",
            sensor_timestamp="sensor_timestamp",
            actual_exposure="actual_exposure",
        )
    )

    class Frame:
        def get_frame_number(self):
            return 3

        def get_timestamp(self):
            return 1000.0

        def get_frame_timestamp_domain(self):
            return "timestamp_domain.global_time"

        def supports_frame_metadata(self, key):
            return key != "actual_exposure"

        def get_frame_metadata(self, key):
            return 5000 if key == "frame_timestamp" else 2**32 - 5000

        def get_data(self):
            return np.zeros((2, 2, 3), dtype=np.uint8)

    camera._callback("color")(Frame())
    color = camera.buffers["color"][-1]
    assert color.exposure_epoch_ns == 990_000_000
    camera.buffers["depth"].append(Packet(Frame(), 1, 998.0, color.domain, 0, 989_000_000, {}))
    camera.buffers["depth"].append(Packet(Frame(), 2, 1001.0, color.domain, 0, 1001_000_000, {}))
    paired = camera.read(timeout_s=0)
    assert paired.depth_packet.number == 1
    assert paired.skew_ms == 1
    assert "midpoint" in paired.pair_clock
    with pytest.raises(TimeoutError):
        camera.read(timeout_s=0, after_color=3)
