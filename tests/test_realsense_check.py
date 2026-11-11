import csv

import cv2
import numpy as np
import pytest

from scripts import check_realsense


def test_summary_uses_full_window_and_distinguishes_missing_repeated_and_reset_frames():
    rows = [
        {
            "frame_number": number,
            "callback_start_ns": t * 1_000_000_000,
            "callback_end_ns": t * 1_000_000_000 + 1000,
            "device_timestamp_ms": t * 1000.0,
            "timestamp_domain": "hardware_clock",
        }
        for t, number in enumerate((10, 11, 11, 14))
    ]
    summary = check_realsense.summarize(rows, 4)
    assert summary["unique_frames"] == 3
    assert summary["unique_hz"] == 0.75
    assert summary["repeats"] == 1
    assert summary["missed_frame_ids"] == 2
    assert summary["device_counter_hz"] == pytest.approx(4 / 3)
    # Quiet periods at the beginning/end count against full-window throughput.
    assert check_realsense.summarize(rows[:2], 15)["unique_hz"] == pytest.approx(2 / 15)
    rows[-1]["frame_number"] = 1
    reset = check_realsense.summarize(rows, 4)
    assert reset["counter_resets"] == 1
    assert reset["unique_frames"] == 3
    assert "device_counter_hz" not in reset


def test_callback_filters_warmup_and_end_and_preserves_integer_timestamps():
    clock = [10_000_000_001]
    window = []
    capture = check_realsense.StreamCapture("color", window, clock=lambda: clock[0])

    class Frame:
        def get_frame_number(self):
            return 7

        def get_timestamp(self):
            return 123.4

        def get_frame_timestamp_domain(self):
            return "hardware_clock"

    capture(Frame())
    assert not capture.rows
    window[:] = [clock[0] + 1, clock[0] + 100]
    capture(Frame())
    assert not capture.rows
    clock[0] += 1
    frame = Frame()
    capture(frame)
    assert capture.rows[0]["callback_start_ns"] == 10_000_000_002
    assert capture.rows[0]["frame_number"] == 7
    assert capture.latest is frame
    clock[0] = window[1]
    capture(Frame())
    assert len(capture.rows) == 1


def test_callback_errors_are_reported_to_the_main_thread():
    class BrokenFrame:
        def get_frame_number(self):
            raise RuntimeError("device disconnected")

    capture = check_realsense.StreamCapture("depth", [0, 2], clock=lambda: 1)
    capture(BrokenFrame())
    assert capture.error == "RuntimeError: device disconnected"
    assert not capture.rows


def test_empty_capture_reports_zero_throughput():
    summary = check_realsense.summarize([], 15)
    assert summary["received_frames"] == 0
    assert summary["unique_hz"] == 0
    assert "device_counter_hz" not in summary


def test_native_sdk_callbacks_capture_30_and_60_hz_independently(tmp_path):
    """Use real SDK software sensors, without a USB device or administrator access."""
    rs = pytest.importorskip("pyrealsense2")
    device = rs.software_device()
    start_ns = 10_000_000_001
    clock = [start_ns]
    window = [start_ns, start_ns + 1_000_000_000]
    captures, sensors, profiles, pixels = {}, {}, {}, {}
    try:
        for uid, (kind, settings) in enumerate(check_realsense.PROFILES["usb2-lowres"].items()):
            width, height, fps, pixel_format = settings
            sensor = device.add_sensor(kind)
            stream = rs.video_stream()
            stream.type, stream.fmt = getattr(rs.stream, kind), getattr(rs.format, pixel_format)
            stream.uid, stream.width, stream.height, stream.fps = uid, width, height, fps
            stream.bpp = 3 if kind == "color" else 2
            profile = sensor.add_video_stream(stream).as_video_stream_profile()
            _, selected = check_realsense.find_stream(rs, device, kind, settings)
            assert selected.fps() == fps
            with pytest.raises(ValueError, match="unsupported"):
                check_realsense.find_stream(
                    rs, device, kind, [width + 1, height, fps, pixel_format]
                )
            sensor.open(profile)
            capture = check_realsense.StreamCapture(kind, window, clock=lambda: clock[0])
            sensor.start(capture)
            captures[kind], sensors[kind], profiles[kind] = capture, sensor, profile
            pixels[kind] = (
                np.full((height, width, 3), 128, dtype=np.uint8)
                if kind == "color"
                else np.full((height, width), 500, dtype=np.uint16)
            )
        pixels["depth"][0, 0] = 0
        pixels["depth"][0, 1] = 65535
        for tick in range(60):
            clock[0] = start_ns + round(tick * 1e9 / 60)
            for kind in ("color", "depth"):
                if kind == "color" and tick % 2:
                    continue
                frame = rs.software_video_frame()
                frame.pixels = pixels[kind].data
                frame.bpp = 3 if kind == "color" else 2
                frame.stride = pixels[kind].shape[1] * frame.bpp
                frame.profile = profiles[kind]
                frame.frame_number = tick // 2 + 1 if kind == "color" else tick + 1
                frame.timestamp = tick * 1000 / 60
                frame.domain = rs.timestamp_domain.hardware_clock
                sensors[kind].on_video_frame(frame)
    finally:
        for sensor in sensors.values():
            sensor.stop()
            sensor.close()
    report = check_realsense.save_capture(tmp_path, captures, 1.0, 0.001)
    assert report["color"]["unique_hz"] == 30
    assert report["depth"]["unique_hz"] == 60
    assert report["depth"]["missed_frame_ids"] == 0
    assert report["color"]["missed_frame_ids"] == 0
    with (tmp_path / "frames.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 90
    assert int(rows[0]["callback_start_ns"]) == start_ns
    np.testing.assert_array_equal(cv2.imread(str(tmp_path / "depth_raw.png"), -1), pixels["depth"])
    assert cv2.imread(str(tmp_path / "color.png")).shape == (240, 424, 3)
    assert (tmp_path / "depth_preview.png").is_file()
