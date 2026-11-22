"""Latest-frame RGB capture from UVC webcams or RealSense color sensors."""

import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass

import cv2
import numpy as np

from envs.so101_vision.realsense import find_rgb_stream, intrinsic


@dataclass(frozen=True)
class AlignedDepth:
    metres: np.ndarray
    number: int
    timestamp_ms: float
    timestamp_domain: str


@dataclass(frozen=True)
class RGBFrame:
    rgb: np.ndarray
    received_ns: int
    number: int
    device_timestamp_ms: float | None = None
    timestamp_domain: str = "host_arrival"
    depth: AlignedDepth | None = None


class RGBCamera:
    """Capture continuously; the control loop never waits on a camera queue."""

    def __init__(self, source: str, image_size: tuple[int, int], fps: int = 30, *, depth=False):
        self.kind, separator, self.address = source.partition(":")
        if self.kind not in ("uvc", "realsense") or not separator or not self.address:
            raise ValueError("camera source must be uvc:INDEX or realsense:SERIAL")
        self.image_size, self.fps = image_size, fps
        if depth and self.kind != "realsense":
            raise ValueError("external RGB-D requires a RealSense source")
        self.with_depth = depth
        self.metadata = {"source": source, "image_size": image_size, "requested_fps": fps}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._latest = self._error = None

    def _publish(self, rgb, received_ns, number, timestamp=None, domain="host_arrival", depth=None):
        if rgb.shape != (*self.image_size, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"camera must deliver RGB uint8 at {self.image_size}")
        if depth is not None and depth.metres.shape != self.image_size:
            raise ValueError("aligned external depth shape differs from RGB")
        frame = RGBFrame(rgb.copy(), received_ns, number, timestamp, domain, depth)
        with self._lock:
            if self._latest is not None:
                if frame.number == self._latest.number:
                    return
                if (
                    depth is not None
                    and self._latest.depth is not None
                    and depth.number == self._latest.depth.number
                ):
                    return
            self._latest = frame

    def _rgbd_callback(self, frame):
        received = time.perf_counter_ns()
        try:
            pair = frame.as_frameset()
            color, raw = pair.get_color_frame(), pair.get_depth_frame()
            if not color or not raw:
                return
            stamp, domain = color.get_timestamp(), str(color.get_frame_timestamp_domain())
            depth_stamp, depth_domain = raw.get_timestamp(), str(raw.get_frame_timestamp_domain())
            if domain == depth_domain and abs(stamp - depth_stamp) > 1000 / self.fps:
                return
            aligned = self.align.process(pair).get_depth_frame()
            metres = np.asanyarray(aligned.get_data()).astype(np.float32) * raw.get_units()
            depth = AlignedDepth(metres, raw.get_frame_number(), depth_stamp, depth_domain)
            self._publish(
                np.asanyarray(color.get_data()),
                received,
                color.get_frame_number(),
                stamp,
                domain,
                depth,
            )
        except (RuntimeError, ValueError, TypeError, OSError) as error:
            self._error = error

    def _callback(self, frame):
        received = time.perf_counter_ns()
        try:
            self._publish(
                np.asanyarray(frame.get_data()),
                received,
                frame.get_frame_number(),
                frame.get_timestamp(),
                str(frame.get_frame_timestamp_domain()),
            )
        except (RuntimeError, ValueError, TypeError, OSError) as error:
            self._error = error

    def _read_uvc(self):
        number = 0
        try:
            while not self._stop.is_set():
                ok, bgr = self.capture.read()
                received = time.perf_counter_ns()
                if not ok:
                    raise RuntimeError("UVC camera stopped delivering frames")
                number += 1
                self._publish(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), received, number)
        except (RuntimeError, ValueError, OSError, cv2.error) as error:
            self._error = error
        finally:
            self.capture.release()

    def latest(self):
        if self._error is not None:
            raise RuntimeError(f"{self.metadata['source']}: {self._error}") from self._error
        with self._lock:
            return self._latest

    def __enter__(self):
        self.resources = ExitStack()
        try:
            height, width = self.image_size
            if self.with_depth:
                import pyrealsense2 as rs

                config = rs.config()
                config.enable_device(self.address)
                config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, self.fps)
                config.enable_stream(rs.stream.depth, width, height, rs.format.z16, self.fps)
                self.align = rs.align(rs.stream.color)
                pipeline = rs.pipeline()
                profile = pipeline.start(config, self._rgbd_callback)
                self.resources.callback(pipeline.stop)
                color = profile.get_stream(rs.stream.color).as_video_stream_profile()
                self.metadata.update(intrinsics=intrinsic(color), depth_aligned_to="external_rgb")
            elif self.kind == "realsense":
                import pyrealsense2 as rs

                self.context = rs.context()
                devices = {
                    device.get_info(rs.camera_info.serial_number): device
                    for device in self.context.query_devices()
                }
                if self.address not in devices:
                    raise ValueError(f"RealSense serial not connected: {self.address}")
                sensor, profile = find_rgb_stream(
                    rs, devices[self.address], (width, height, self.fps)
                )
                self.metadata["intrinsics"] = intrinsic(profile)
                sensor.open(profile)
                self.resources.callback(sensor.close)
                sensor.start(self._callback)
                self.resources.callback(sensor.stop)
            else:
                address = int(self.address) if self.address.isdecimal() else self.address
                self.capture = cv2.VideoCapture(address)
                self.thread = None
                self.resources.callback(self._stop_uvc)
                if not self.capture.isOpened():
                    raise RuntimeError(f"could not open UVC camera {self.address}")
                for key, value in (
                    (cv2.CAP_PROP_FRAME_WIDTH, width),
                    (cv2.CAP_PROP_FRAME_HEIGHT, height),
                    (cv2.CAP_PROP_FPS, self.fps),
                    (cv2.CAP_PROP_BUFFERSIZE, 1),
                ):
                    self.capture.set(key, value)
                self.metadata["reported_fps"] = self.capture.get(cv2.CAP_PROP_FPS)
                thread = threading.Thread(target=self._read_uvc, daemon=True)
                thread.start()
                self.thread = thread
            return self
        except BaseException:
            self.resources.close()
            raise

    def _stop_uvc(self):
        self._stop.set()
        if self.thread is None:
            self.capture.release()
        else:
            self.thread.join(timeout=2)

    def __exit__(self, *_):
        self.resources.close()
