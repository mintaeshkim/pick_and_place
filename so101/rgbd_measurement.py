"""25 Hz perception timing and accuracy metrics, independent of robot motion."""

import time

import numpy as np


def packet_timing(packet, ready_ns, ready_wall_ns, prefix):
    global_clock = packet.domain.endswith("global_time")
    return {
        f"{prefix}_id": packet.number,
        f"{prefix}_callback_ns": packet.received_ns,
        f"{prefix}_timestamp_ms": packet.timestamp_ms,
        f"{prefix}_domain": packet.domain,
        f"{prefix}_callback_age_ms": (ready_ns - packet.received_ns) / 1e6,
        f"{prefix}_sdk_age_estimate_ms": ready_wall_ns / 1e6 - packet.timestamp_ms
        if global_clock
        else None,
        f"{prefix}_exposure_age_estimate_ms": (ready_wall_ns - packet.exposure_epoch_ns) / 1e6
        if packet.exposure_epoch_ns is not None
        else None,
    }


def measure(
    camera,
    estimator,
    seconds,
    hz=25,
    truth=None,
    clock=time.perf_counter_ns,
    wall_clock=time.time_ns,
    sleep=time.sleep,
):
    if not np.isfinite(seconds) or seconds <= 0 or hz <= 0:
        raise ValueError("measurement duration and rate must be positive")
    period = round(1e9 / hz)
    start = due = clock()
    end = start + round(seconds * 1e9)
    previous = None
    while due < end:
        now = clock()
        if now < due:
            sleep((due - now) / 1e9)
        begun = clock()
        frame = camera.read(timeout_s=0)
        age = (begun - frame.color.received_ns) / 1e6
        result = (
            estimator.estimate(frame.rgb, frame.depth)
            if age <= 100 and frame.skew_ms <= 25
            else None
        )
        ready, ready_wall = clock(), wall_clock()
        identity = (frame.color.number, frame.depth_packet.number)
        fresh = previous is None or identity[0] != previous[0]
        detected = result is not None and result.cube.detected
        row = {
            "scheduled_ns": due,
            "start_ns": begun,
            "ready_ns": ready,
            "ready_epoch_ns": ready_wall,
            "processing_ms": (ready - begun) / 1e6,
            "lateness_ms": max(0.0, (begun - due) / 1e6),
            "deadline_met": int(ready <= due + period),
            "skipped_slots": max(0, (ready - due) // period),
            "fresh_rgb": int(fresh),
            "detected": int(detected),
            "fresh_depth": int(previous is None or identity[1] != previous[1]),
            "reason": result.reason if result else "stale RGB or RGB/depth skew above 25 ms",
            "pair_skew_ms": frame.skew_ms,
            "pair_clock": frame.pair_clock,
            "x_m": float(result.cube.position_m[0]) if detected else None,
            "y_m": float(result.cube.position_m[1]) if detected else None,
            "z_m": float(result.cube.position_m[2]) if detected else None,
            "face_width_m": result.face_size_m[0] if detected else None,
            "face_height_m": result.face_size_m[1] if detected else None,
            "plane_rms_m": result.plane_rms_m if detected else None,
            "depth_points": result.points if detected else 0,
            **packet_timing(frame.color, ready, ready_wall, "color"),
            **packet_timing(frame.depth_packet, ready, ready_wall, "depth"),
        }
        if truth is not None:
            row.update(
                {f"truth_{axis}_m": float(value) for axis, value in zip("xyz", truth, strict=True)}
            )
            row["error_m"] = (
                float(np.linalg.norm(result.cube.position_m - truth)) if detected else None
            )
        previous = identity
        due += (row["skipped_slots"] + 1) * period
        yield row, frame, result
    if clock() < end:
        sleep((end - clock()) / 1e9)


def statistics(values):
    values = np.array([v for v in values if v is not None], dtype=float)
    return (
        {
            "count": len(values),
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
            "max": float(values.max()),
        }
        if len(values)
        else None
    )


def summarize(rows, seconds):
    good = [r for r in rows if r["detected"] and r["fresh_rgb"] and r["fresh_depth"]]
    result = {
        "ticks": len(rows),
        "tick_hz": len(rows) / seconds,
        "fresh_valid_xyz_hz": len(good) / seconds,
        "detection_fraction": sum(r["detected"] for r in rows) / len(rows) if rows else 0.0,
        "repeated_rgb_ticks": sum(not r["fresh_rgb"] for r in rows),
        "repeated_depth_ticks": sum(not r["fresh_depth"] for r in rows),
        "deadline_misses": sum(not r["deadline_met"] for r in rows),
        "skipped_slots": sum(r["skipped_slots"] for r in rows),
    }
    keys = [
        "processing_ms",
        "lateness_ms",
        "pair_skew_ms",
        *[
            f"{kind}_{metric}_ms"
            for kind in ("color", "depth")
            for metric in ("callback_age", "sdk_age_estimate", "exposure_age_estimate")
        ],
    ]
    result.update({key: statistics([r[key] for r in rows]) for key in keys})
    result["negative_sdk_age_ticks"] = sum(
        any(
            r[f"{kind}_sdk_age_estimate_ms"] is not None and r[f"{kind}_sdk_age_estimate_ms"] < 0
            for kind in ("color", "depth")
        )
        for r in rows
    )
    result["timing_note"] = (
        "Callback age is measured on the host. SDK/exposure age estimates rely on "
        "SDK global clock mapping and metadata; physical latency is not independently verified."
    )
    if good and "error_m" in good[0]:
        positions = np.array([[r[f"{axis}_m"] for axis in "xyz"] for r in good])
        truth = np.array([good[0][f"truth_{axis}_m"] for axis in "xyz"])
        result["accuracy"] = {
            "fresh_frames": len(good),
            "error_m": statistics([r["error_m"] for r in good]),
            "bias_xyz_m": (positions.mean(axis=0) - truth).tolist(),
            "jitter_xyz_std_m": positions.std(axis=0).tolist(),
            "jitter_radius_m": statistics(
                np.linalg.norm(positions - positions.mean(axis=0), axis=1)
            ),
        }
    return result
