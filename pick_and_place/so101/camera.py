"""Minimal RGB camera source for calibration and deployment."""

from typing import Self

import cv2
from numpy.typing import NDArray


class OpenCVCamera:
    def __init__(self, index: int | str, width: int = 640, height: int = 480, fps: int = 30):
        self.index = index
        self.width = width
        self.height = height
        self.fps = fps
        self.capture: cv2.VideoCapture | None = None

    def connect(self) -> None:
        capture = cv2.VideoCapture(self.index)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        capture.set(cv2.CAP_PROP_FPS, self.fps)
        if not capture.isOpened():
            capture.release()
            raise ConnectionError(f"could not open camera {self.index!r}")
        self.capture = capture

    def read(self) -> NDArray:
        if self.capture is None:
            raise RuntimeError("camera is not connected")
        ok, frame = self.capture.read()
        if not ok:
            raise RuntimeError("camera frame capture failed")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def __enter__(self) -> Self:
        self.connect()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def parse_camera(value: str) -> int | str:
    return int(value) if value.isdigit() else value
