"""Latest-frame RGB capture from UVC webcams or RealSense color sensors."""

import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass

import cv2
import numpy as np

from envs.so101_vision.realsense import find_rgb_stream, intrinsic


@dataclass(frozen=True)
class RGBFrame:
    rgb: np.ndarray
    received_ns: int
    number: int
    device_timestamp_ms: float | None = None
    timestamp_domain: str = "host_arrival"


class RGBCamera:
    """Capture continuously; the control loop never waits on a camera queue."""

    def __init__(self, source: str, image_size: tuple[int, int], fps: int = 30):
        self.kind, separator, self.address = source.partition(":")
        if self.kind not in ("uvc", "realsense") or not separator or not self.address:
            raise ValueError("camera source must be uvc:INDEX or realsense:SERIAL")
        self.image_size, self.fps = image_size, fps
        self.metadata = {"source": source, "image_size": image_size, "requested_fps": fps}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._latest = self._error = None

    def _publish(self, rgb, received_ns, number, timestamp=None, domain="host_arrival"):
        if rgb.shape != (*self.image_size, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"camera must deliver RGB uint8 at {self.image_size}")
        frame = RGBFrame(rgb.copy(), received_ns, number, timestamp, domain)
        with self._lock:
            if self._latest is None or frame.number != self._latest.number:
                self._latest = frame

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
            if self.kind == "realsense":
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
