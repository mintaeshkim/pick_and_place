"""Enumerate RealSense cameras or check concurrent RGB-D capture without moving the arm."""

import argparse
import csv
import json
import math
import platform
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

PROFILES = {
    "usb3": {"color": [1280, 720, 30, "rgb8"], "depth": [848, 480, 30, "z16"]},
    "usb2": {"color": [640, 480, 30, "rgb8"], "depth": [640, 480, 15, "z16"]},
}


def intrinsic(stream):
    value = stream.as_video_stream_profile().get_intrinsics()
    return {key: getattr(value, key) for key in ("width", "height", "fx", "fy", "ppx", "ppy")} | {
        "distortion_model": str(value.model),
        "coefficients": list(value.coeffs),
    }


def summarize(rows):
    result = {"framesets": len(rows)}
    if len(rows) < 2:
        raise RuntimeError("fewer than two RGB-D framesets received")
    elapsed = (rows[-1]["read_end_ns"] - rows[0]["read_end_ns"]) / 1e9
    if elapsed <= 0:
        raise ValueError("host timestamps must advance")
    result["framesets_hz"] = (len(rows) - 1) / elapsed
    for kind in ("color", "depth"):
        changes = np.diff([row[f"{kind}_frame"] for row in rows])
        result[f"{kind}_repeats"] = int(np.count_nonzero(changes == 0))
        result[f"{kind}_counter_resets"] = int(np.count_nonzero(changes < 0))
        result[f"{kind}_missed_frame_ids"] = int(np.maximum(changes - 1, 0).sum())
        result[f"{kind}_unique_hz"] = int(np.count_nonzero(changes > 0)) / elapsed
    result["depth_valid_fraction_mean"] = float(np.mean([r["depth_valid_fraction"] for r in rows]))
    return result


def record(pipeline, output, start_ns, end_ns, stop, depth_scale_m):
    rows, latest = [], None
    try:
        with (output / "frames.csv").open("x", newline="", buffering=1) as file:
            writer = None
            while not stop.is_set() and time.perf_counter_ns() < end_ns:
                before = time.perf_counter_ns()
                frames = pipeline.wait_for_frames(2000)
                received = time.perf_counter_ns()
                if received < start_ns:
                    continue  # Drain startup frames while exposure settles.
                if received >= end_ns:
                    break
                color, depth = frames.get_color_frame(), frames.get_depth_frame()
                if not color or not depth:
                    continue
                rgb = np.asanyarray(color.get_data())
                raw_depth = np.asanyarray(depth.get_data())
                row = {"read_start_ns": before, "read_end_ns": received}
                for kind, frame in (("color", color), ("depth", depth)):
                    row[f"{kind}_frame"] = frame.get_frame_number()
                    row[f"{kind}_timestamp_ms"] = frame.get_timestamp()
                    row[f"{kind}_clock"] = str(frame.get_frame_timestamp_domain())
                row["depth_valid_fraction"] = np.count_nonzero(raw_depth) / raw_depth.size
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                rows.append(row)
                latest = rgb.copy(), raw_depth.copy()
    finally:
        if latest is not None:
            rgb, raw_depth = latest
            scaled = np.clip((raw_depth * depth_scale_m - 0.15) / 0.85, 0, 1)
            preview = cv2.applyColorMap(np.uint8(255 * (1 - scaled)), cv2.COLORMAP_TURBO)
            preview[raw_depth == 0] = 0
            for name, image in (
                ("color.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)),
                ("depth_raw.png", raw_depth),
                ("depth_preview.png", preview),
            ):
                if not cv2.imwrite(str(output / name), image):
                    raise OSError(f"could not save {output / name}")
    return summarize(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--list", action="store_true", help="enumerate only (default without --output)"
    )
    parser.add_argument("--serials", nargs="+", help="selected camera serials; otherwise use all")
    parser.add_argument("--output", type=Path, help="new or empty capture directory")
    parser.add_argument("--seconds", type=float, default=15)
    parser.add_argument("--usb2", action="store_true", help="RGB 640x480@30, depth 640x480@15")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and positive")
    try:
        import pyrealsense2 as rs
    except ImportError:
        parser.exit(1, "RealSense SDK missing; see the D435i section in README.md.\n")

    context = rs.context()
    devices = {}
    try:
        connected = list(context.query_devices())
    except RuntimeError as error:
        parser.exit(1, f"SDK device access failed: {error}. On macOS, retry with sudo.\n")
    for device in connected:
        info = {
            key: device.get_info(getattr(rs.camera_info, key))
            if device.supports(getattr(rs.camera_info, key))
            else "unknown"
            for key in ("name", "serial_number", "firmware_version", "usb_type_descriptor")
        }
        devices[info["serial_number"]] = info
    print(json.dumps(list(devices.values()), indent=2))
    if not devices:
        parser.exit(
            1, "No RealSense devices visible to SDK. Check USB access; macOS may require sudo.\n"
        )
    if args.list or args.output is None:
        return
    serials = args.serials or sorted(devices)
    if len(set(serials)) != len(serials) or any(s not in devices for s in serials):
        parser.error("--serials must name distinct connected cameras")
    if not args.usb2 and any(
        not devices[s]["usb_type_descriptor"].startswith("3") for s in serials
    ):
        parser.exit(1, "USB 2 link detected; select --usb2 explicitly or use USB 3 cables.\n")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("--output must be a new or empty directory")
    session = {
        "schema_version": 1,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "sdk_version": rs.__version__,
        "platform": platform.platform(),
        "status": "running",
        "seconds": args.seconds,
        "warmup_s": 2,
        "profile": PROFILES["usb2" if args.usb2 else "usb3"],
        "depth_preview_range_m": [0.15, 1.0],
        "timing_note": "Host read times are not exposure times; device clocks are not interchangeable.",
        "cameras": {},
    }

    def save():
        temporary = args.output / "session.tmp"
        temporary.write_text(json.dumps(session, indent=2, allow_nan=False) + "\n")
        temporary.replace(args.output / "session.json")

    pipelines, stop = {}, threading.Event()
    save()
    try:
        for serial in serials:
            pipeline, config = rs.pipeline(context), rs.config()
            config.enable_device(serial)
            for kind, (width, height, fps, pixel_format) in session["profile"].items():
                config.enable_stream(
                    getattr(rs.stream, kind), width, height, getattr(rs.format, pixel_format), fps
                )
            profile = pipeline.start(config)
            pipelines[serial] = pipeline
            color, depth = profile.get_stream(rs.stream.color), profile.get_stream(rs.stream.depth)
            extrinsic = depth.get_extrinsics_to(color)
            session["cameras"][serial] = devices[serial] | {
                "color_intrinsic": intrinsic(color),
                "depth_intrinsic": intrinsic(depth),
                "depth_scale_m": profile.get_device().first_depth_sensor().get_depth_scale(),
                "depth_to_color": {
                    "rotation_column_major": list(extrinsic.rotation),
                    "translation_m": list(extrinsic.translation),
                },
            }
            (args.output / serial).mkdir()
        save()
        start_ns = time.perf_counter_ns() + 2_000_000_000
        end_ns = start_ns + round(args.seconds * 1e9)
        session.update(start_ns=start_ns, end_ns=end_ns)
        with ThreadPoolExecutor(max_workers=len(pipelines)) as pool:
            futures = {
                pool.submit(
                    record,
                    pipe,
                    args.output / serial,
                    start_ns,
                    end_ns,
                    stop,
                    session["cameras"][serial]["depth_scale_m"],
                ): serial
                for serial, pipe in pipelines.items()
            }
            try:
                for future in as_completed(futures):
                    serial = futures[future]
                    session["cameras"][serial]["capture"] = future.result()
                    save()
            finally:
                stop.set()
        session["status"] = "completed"
    except BaseException as error:
        session["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        session["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        for pipeline in reversed(list(pipelines.values())):
            try:
                pipeline.stop()
            except RuntimeError as error:
                session.setdefault("disconnect_errors", []).append(str(error))
        save()
    print(json.dumps(session, indent=2))


if __name__ == "__main__":
    main()
