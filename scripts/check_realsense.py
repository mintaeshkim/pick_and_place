"""Enumerate RealSense cameras or measure concurrent RGB capture."""

import argparse
import csv
import json
import math
import platform
import time
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from envs.so101_vision.realsense import RGB_PROFILES, find_rgb_stream, intrinsic

FRAME_FIELDS = [
    "frame_number",
    "device_timestamp_ms",
    "timestamp_domain",
    "callback_start_ns",
    "callback_end_ns",
]


class StreamCapture:
    """Keep callback metadata and the latest frame for the preview."""

    def __init__(self, window, clock=time.perf_counter_ns):
        self.window, self.clock = window, clock
        self.rows, self.latest, self.error = [], None, None

    def __call__(self, frame):
        received = self.clock()
        if not self.window or not self.window[0] <= received < self.window[1]:
            return
        try:
            row = {
                "frame_number": frame.get_frame_number(),
                "device_timestamp_ms": frame.get_timestamp(),
                "timestamp_domain": str(frame.get_frame_timestamp_domain()),
                "callback_start_ns": received,
            }
            self.latest = frame
            row["callback_end_ns"] = self.clock()
            self.rows.append(row)
        except (RuntimeError, ValueError) as error:
            self.error = f"{type(error).__name__}: {error}"


def summarize(rows, window_s):
    ids = np.array([row["frame_number"] for row in rows], dtype=np.int64)
    changes = np.diff(ids)
    times = np.array([row["callback_start_ns"] for row in rows], dtype=np.int64)
    unique = int(len(rows) - np.count_nonzero(changes == 0))
    result = {
        "received_frames": len(rows),
        "unique_frames": unique,
        "unique_hz": unique / window_s if window_s > 0 else 0.0,
        "repeats": int(np.count_nonzero(changes == 0)),
        "counter_resets": int(np.count_nonzero(changes < 0)),
        "missed_frame_ids": int(np.maximum(changes - 1, 0).sum()),
        "timestamp_domains": sorted({r["timestamp_domain"] for r in rows}),
    }
    if len(rows) >= 2:
        intervals = np.diff(times) / 1e6
        if np.any(intervals <= 0):
            raise ValueError("host callback timestamps must advance within each stream")
        result.update(
            interval_median_ms=float(np.median(intervals)),
            interval_p95_ms=float(np.percentile(intervals, 95)),
            interval_max_ms=float(intervals.max()),
        )
        device_s = (rows[-1]["device_timestamp_ms"] - rows[0]["device_timestamp_ms"]) / 1000
        if device_s > 0 and not result["counter_resets"] and len(result["timestamp_domains"]) == 1:
            result["device_counter_hz"] = float((ids[-1] - ids[0]) / device_s)
    if rows:
        result["callback_duration_p95_ms"] = float(
            np.percentile([(r["callback_end_ns"] - r["callback_start_ns"]) / 1e6 for r in rows], 95)
        )
    return result


def save_capture(output, capture, window_s):
    with (output / "frames.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FRAME_FIELDS)
        writer.writeheader()
        writer.writerows(capture.rows)
    report = summarize(capture.rows, window_s)
    if capture.error:
        report["error"] = capture.error
    if capture.latest is not None:
        pixels = np.asanyarray(capture.latest.get_data())
        path = output / "color.png"
        if not cv2.imwrite(str(path), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)):
            raise OSError(f"could not save {path}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--list", action="store_true", help="enumerate only (default without --output)"
    )
    parser.add_argument("--serials", nargs="+", help="selected camera serials; otherwise use all")
    parser.add_argument("--output", type=Path, help="new or empty capture directory")
    parser.add_argument("--seconds", type=float, default=15)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--usb2", action="store_true", help="RGB 640x480 at 30 FPS")
    modes.add_argument("--usb2-lowres", action="store_true", help="RGB 424x240 at 30 FPS")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and positive")
    try:
        import pyrealsense2 as rs
    except ImportError:
        parser.exit(1, "Install the RealSense SDK with Python bindings.\n")

    context = rs.context()
    devices, info = {}, {}
    try:
        for device in context.query_devices():
            metadata = {
                key: device.get_info(getattr(rs.camera_info, key))
                if device.supports(getattr(rs.camera_info, key))
                else "unknown"
                for key in ("name", "serial_number", "firmware_version", "usb_type_descriptor")
            }
            serial = metadata["serial_number"]
            devices[serial], info[serial] = device, metadata
    except RuntimeError as error:
        parser.exit(1, f"SDK device access failed: {error}. On macOS, retry with sudo.\n")
    print(json.dumps(list(info.values()), indent=2))
    if not devices:
        parser.exit(
            1, "No RealSense devices visible to SDK. Check USB access; macOS may require sudo.\n"
        )
    if args.list or args.output is None:
        return
    serials = args.serials or sorted(devices)
    if len(set(serials)) != len(serials) or any(s not in devices for s in serials):
        parser.error("--serials must name distinct connected cameras")
    mode = "usb2-lowres" if args.usb2_lowres else "usb2" if args.usb2 else "usb3"
    if mode == "usb3" and any(not info[s]["usb_type_descriptor"].startswith("3") for s in serials):
        parser.exit(1, "USB 2 link detected; select --usb2 or --usb2-lowres explicitly.\n")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("--output must be a new or empty directory")
    session = {
        "schema_version": 3,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "sdk_version": rs.__version__,
        "platform": platform.platform(),
        "status": "running",
        "seconds": args.seconds,
        "warmup_s": 2,
        "mode": mode,
        "color_profile": [*RGB_PROFILES[mode], "rgb8"],
        "timing_note": "Host callback times use monotonic nanoseconds. Device timestamps use milliseconds.",
        "cameras": {serial: dict(info[serial]) for serial in serials},
    }

    def save():
        temporary = args.output / "session.tmp"
        temporary.write_text(json.dumps(session, indent=2, allow_nan=False) + "\n")
        temporary.replace(args.output / "session.json")

    window, captures = [], {}
    save()
    try:
        selected = {
            serial: find_rgb_stream(rs, devices[serial], RGB_PROFILES[mode]) for serial in serials
        }
        for serial, (_, profile) in selected.items():
            session["cameras"][serial]["color_intrinsic"] = intrinsic(profile)
            captures[serial] = StreamCapture(window)
            (args.output / serial).mkdir()
        save()
        with ExitStack() as stack:
            for serial, (sensor, profile) in selected.items():
                sensor.open(profile)
                stack.callback(sensor.close)
                sensor.start(captures[serial])
                stack.callback(sensor.stop)
            start_ns = time.perf_counter_ns() + 2_000_000_000
            window[:] = [start_ns, start_ns + round(args.seconds * 1e9)]
            session.update(start_ns=window[0], planned_end_ns=window[1])
            try:
                while time.perf_counter_ns() < window[1]:
                    for serial, capture in captures.items():
                        if capture.error:
                            raise RuntimeError(f"{serial}: {capture.error}")
                    time.sleep(min(0.1, max(0.0, (window[1] - time.perf_counter_ns()) / 1e9)))
                if any(len(capture.rows) < 2 for capture in captures.values()):
                    raise RuntimeError("fewer than two RGB frames received on at least one camera")
            finally:
                window[1] = min(window[1], time.perf_counter_ns())
        session["status"] = "completed"
    except BaseException as error:
        session["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        session["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        session["end_ns"] = window[1] if window else None
        window_s = max(0.0, (window[1] - window[0]) / 1e9) if window else 0.0
        session["measured_window_s"] = window_s
        for serial, capture in captures.items():
            session["cameras"][serial]["capture"] = save_capture(
                args.output / serial, capture, window_s
            )
        save()
    print(
        json.dumps(
            {serial: meta["capture"] for serial, meta in session["cameras"].items()}, indent=2
        )
    )
    print(f"Saved RGB previews and capture logs to {args.output}")


if __name__ == "__main__":
    main()
