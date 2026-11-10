"""One RealSense RGB-D camera with independent callbacks and bounded frame buffers."""

import json
import threading
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PROFILES = {
    "usb3": {"color": [1280, 720, 30, "rgb8"], "depth": [848, 480, 30, "z16"]},
    "usb2": {"color": [640, 480, 30, "rgb8"], "depth": [640, 480, 15, "z16"]},
    "usb2-lowres": {"color": [424, 240, 30, "rgb8"], "depth": [480, 270, 60, "z16"]},
}


def intrinsic(stream):
    value = stream.as_video_stream_profile().get_intrinsics()
    return {key: getattr(value, key) for key in ("width", "height", "fx", "fy", "ppx", "ppy")} | {
        "distortion_model": str(value.model),
        "coefficients": list(value.coeffs),
    }


def find_stream(rs, device, kind, settings):
    width, height, fps, pixel_format = settings
    for sensor in device.query_sensors():
        for profile in sensor.get_stream_profiles():
            if (
                profile.stream_type() != getattr(rs.stream, kind)
                or profile.format() != getattr(rs.format, pixel_format)
                or profile.fps() != fps
                or not profile.is_video_stream_profile()
            ):
                continue
            video = profile.as_video_stream_profile()
            if (video.width(), video.height()) == (width, height):
                return sensor, profile
    raise ValueError(f"unsupported {kind} profile: {settings}; no fallback was applied")


@dataclass(frozen=True)
class Packet:
    frame: object
    number: int
    timestamp_ms: float
    domain: str
    received_ns: int
    exposure_epoch_ns: int | None
    metadata: dict

    def timing(self):
        return {
            "frame_number": self.number,
            "timestamp_ms": self.timestamp_ms,
            "domain": self.domain,
            "received_ns": self.received_ns,
            "exposure_epoch_ns": self.exposure_epoch_ns,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class RGBDFrame:
    rgb: np.ndarray
    depth: np.ndarray
    color: Packet
    depth_packet: Packet
    skew_ms: float
    pair_clock: str


class RealSenseRGBD:
    def __init__(self, serial: str, mode: str = "usb2-lowres"):
        self.serial, self.mode = serial, mode
        self.condition = threading.Condition()
        self.buffers = {kind: deque(maxlen=8) for kind in ("color", "depth")}
        self.error = None
        self.stack = ExitStack()
        self.metadata = {}

    def _callback(self, kind):
        def receive(frame):
            received = time.perf_counter_ns()
            try:
                number, stamp = frame.get_frame_number(), frame.get_timestamp()
                domain = str(frame.get_frame_timestamp_domain())
                metadata = {}
                for key in ("frame_timestamp", "sensor_timestamp", "actual_exposure"):
                    field = getattr(self.rs.frame_metadata_value, key)
                    if frame.supports_frame_metadata(field):
                        metadata[key] = frame.get_frame_metadata(field)
                exposure = None
                if (
                    domain.endswith("global_time")
                    and {"frame_timestamp", "sensor_timestamp"} <= metadata.keys()
                ):
                    # D435i SDK 2.59.1 maps UVC frame timestamp to global time. Metadata is in us.
                    delta = (
                        metadata["sensor_timestamp"] - metadata["frame_timestamp"] + 2**31
                    ) % 2**32 - 2**31
                    exposure = round(stamp * 1e6 + delta * 1000)
                packet = Packet(frame, number, stamp, domain, received, exposure, metadata)
                with self.condition:
                    self.buffers[kind].append(packet)
                    self.condition.notify_all()
            except (RuntimeError, ValueError) as error:
                with self.condition:
                    self.error = error
                    self.condition.notify_all()

        return receive

    def connect(self):
        import pyrealsense2 as rs

        self.rs, self.context = rs, rs.context()
        devices = list(self.context.query_devices())
        device = next(
            (d for d in devices if d.get_info(rs.camera_info.serial_number) == self.serial), None
        )
        if device is None:
            raise ConnectionError(f"RealSense {self.serial} not found")
        selected = {
            kind: find_stream(rs, device, kind, settings)
            for kind, settings in PROFILES[self.mode].items()
        }
        color, depth = selected["color"][1], selected["depth"][1]
        extrinsic = depth.get_extrinsics_to(color)
        self.metadata = {
            "serial_number": self.serial,
            "mode": self.mode,
            "profile": PROFILES[self.mode],
            "sdk_version": rs.__version__,
            "firmware_version": device.get_info(rs.camera_info.firmware_version),
            "usb_type_descriptor": device.get_info(rs.camera_info.usb_type_descriptor),
            "color_intrinsic": intrinsic(color),
            "depth_intrinsic": intrinsic(depth),
            "depth_scale_m": device.first_depth_sensor().get_depth_scale(),
            "depth_to_color": {
                "rotation_column_major": list(extrinsic.rotation),
                "translation_m": list(extrinsic.translation),
            },
        }
        try:
            for kind, (sensor, profile) in selected.items():
                sensor.open(profile)
                self.stack.callback(sensor.close)
                sensor.start(self._callback(kind))
                self.stack.callback(sensor.stop)
            time.sleep(2)
        except BaseException:
            self.close()
            raise

    def read(self, timeout_s=2.0, after_color=None):
        deadline = time.monotonic() + timeout_s
        with self.condition:
            while True:
                if self.error:
                    raise RuntimeError(f"camera callback failed: {self.error}") from self.error
                color, depth = self.buffers["color"], self.buffers["depth"]
                if color and depth and color[-1].number != after_color:
                    rgb = color[-1]
                    comparable = [
                        p
                        for p in depth
                        if p.domain == rgb.domain and p.domain.endswith("global_time")
                    ]
                    if comparable:
                        exposure = [p for p in comparable if p.exposure_epoch_ns is not None]
                        if rgb.exposure_epoch_ns is not None and exposure:
                            near = min(
                                exposure,
                                key=lambda p: abs(p.exposure_epoch_ns - rgb.exposure_epoch_ns),
                            )
                            skew = abs(near.exposure_epoch_ns - rgb.exposure_epoch_ns) / 1e6
                            clock = "SDK exposure midpoint estimate"
                        else:
                            near = min(
                                comparable, key=lambda p: abs(p.timestamp_ms - rgb.timestamp_ms)
                            )
                            skew, clock = (
                                abs(near.timestamp_ms - rgb.timestamp_ms),
                                "SDK global time",
                            )
                    else:
                        near = min(depth, key=lambda p: abs(p.received_ns - rgb.received_ns))
                        skew, clock = (
                            abs(near.received_ns - rgb.received_ns) / 1e6,
                            "host callbacks",
                        )
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("no new RGB-D frame")
                self.condition.wait(remaining)
        return RGBDFrame(
            np.asanyarray(rgb.frame.get_data()).copy(),
            np.asanyarray(near.frame.get_data()).copy(),
            rgb,
            near,
            skew,
            clock,
        )

    def close(self):
        self.stack.close()

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *_):
        self.close()


def save_snapshot(output: Path, sample: RGBDFrame, metadata: dict):
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "frame.npz", rgb=sample.rgb, depth=sample.depth)
    for name, pixels in (
        ("color.png", cv2.cvtColor(sample.rgb, cv2.COLOR_RGB2BGR)),
        ("depth_raw.png", sample.depth),
    ):
        if not cv2.imwrite(str(output / name), pixels):
            raise OSError(f"could not save {output / name}")
    payload = {
        "camera": metadata,
        "color": sample.color.timing(),
        "depth": sample.depth_packet.timing(),
        "pair_skew_ms": sample.skew_ms,
        "pair_clock": sample.pair_clock,
    }
    (output / "frame.json").write_text(json.dumps(payload, indent=2) + "\n")
