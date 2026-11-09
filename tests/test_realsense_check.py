import csv
import threading

import cv2
import numpy as np
import pytest

from scripts import check_realsense


def test_capture_summary_counts_repeated_and_missed_frames_separately():
    rows = [
        {
            "read_end_ns": t * 1_000_000_000,
            "color_frame": color,
            "depth_frame": depth,
            "depth_valid_fraction": 0.75,
        }
        for t, color, depth in zip(range(4), (10, 11, 11, 14), (20, 21, 22, 23), strict=True)
    ]
    summary = check_realsense.summarize(rows)
    assert summary["framesets_hz"] == 1
    assert summary["color_repeats"] == 1
    assert summary["color_missed_frame_ids"] == 2
    assert summary["color_unique_hz"] == pytest.approx(2 / 3)
    assert summary["depth_unique_hz"] == 1
    rows[-1]["depth_frame"] = 1
    assert check_realsense.summarize(rows)["depth_counter_resets"] == 1


def test_capture_preserves_raw_depth_and_integer_host_timestamps(tmp_path, monkeypatch):
    clock = [10_000_000_001]
    depth = np.array([[0, 500], [1000, 65535]], dtype=np.uint16)

    class Frame:
        def __init__(self, number, pixels):
            self.number, self.pixels = number, pixels

        def get_data(self):
            return self.pixels

        def get_frame_number(self):
            return self.number

        def get_timestamp(self):
            return clock[0] / 1e6

        def get_frame_timestamp_domain(self):
            return "hardware_clock"

    class Frames:
        def __init__(self, number):
            self.number = number

        def get_color_frame(self):
            return Frame(self.number, np.full((2, 2, 3), 128, dtype=np.uint8))

        def get_depth_frame(self):
            return Frame(self.number, depth)

    class Pipeline:
        number = 0

        def wait_for_frames(self, timeout_ms):
            clock[0] += 50_000_000
            self.number += 1
            return Frames(self.number)

    monkeypatch.setattr(check_realsense.time, "perf_counter_ns", lambda: clock[0])
    start = clock[0]
    summary = check_realsense.record(
        Pipeline(), tmp_path, start, start + 200_000_000, threading.Event(), 0.001
    )
    assert summary["framesets"] == 3
    assert summary["framesets_hz"] == 20
    assert summary["depth_valid_fraction_mean"] == 0.75
    np.testing.assert_array_equal(cv2.imread(str(tmp_path / "depth_raw.png"), -1), depth)
    with (tmp_path / "frames.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert int(rows[0]["read_start_ns"]) == start
    assert int(rows[0]["read_end_ns"]) == start + 50_000_000
    assert (tmp_path / "color.png").is_file()
    assert (tmp_path / "depth_preview.png").is_file()


def test_empty_capture_does_not_report_success():
    with pytest.raises(RuntimeError, match="fewer than two"):
        check_realsense.summarize([])
