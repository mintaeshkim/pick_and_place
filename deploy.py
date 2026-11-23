"""Run a frozen RGB or RGB-D policy at 25 Hz; --execute enables joint target transmission."""

import argparse
import json
import time
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from config import COMMAND_HISTORY_STEPS
from rl.policy import VisionJointPolicy
from robot.cameras import RGBCamera
from robot.control import JointPolicyCodec, JointTargetController
from robot.hardware import LeRobotSO101
from task.observations import CAMERAS, resize_rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--wrist", required=True, help="uvc:INDEX or realsense:SERIAL")
    parser.add_argument("--external", required=True, help="uvc:INDEX or realsense:SERIAL")
    parser.add_argument("--port", required=True)
    parser.add_argument("--robot-id", required=True)
    parser.add_argument("--output", type=Path, required=True, help="new session directory")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, help="default: the policy's episode horizon")
    parser.add_argument("--max-frame-age-ms", type=float, default=100)
    parser.add_argument("--execute", action="store_true", help="send targets; otherwise read only")
    args = parser.parse_args()
    if args.wrist == args.external:
        parser.error("wrist and external must refer to distinct cameras")
    if args.output.exists():
        parser.error("--output must be a new directory")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if not 0 < args.max_frame_age_ms < float("inf"):
        parser.error("--max-frame-age-ms must be finite and positive")
    torch.set_num_threads(1)
    policy = VisionJointPolicy.load(args.policy, args.device)
    print(
        f"Policy step {policy.metadata['training_step']:,}; 25 Hz; mode: {'execute' if args.execute else 'read only'}."
    )
    with ExitStack() as stack:
        cameras = {
            view: stack.enter_context(
                RGBCamera(
                    getattr(args, view),
                    policy.camera_sizes[view],
                    depth=policy.external_depth and view == "external",
                )
            )
            for view in CAMERAS
        }
        ready_by = time.perf_counter() + 5
        while any(camera.latest() is None for camera in cameras.values()):
            if time.perf_counter() >= ready_by:
                raise RuntimeError("camera startup timed out")
            time.sleep(0.01)
        time.sleep(2)  # Let camera exposure settle before connecting the robot.
        robot = stack.enter_context(
            LeRobotSO101(args.port, args.robot_id, disable_torque_on_disconnect=False)
        )
        try:
            report = run_episode(
                policy,
                robot,
                cameras,
                args.output,
                execute=args.execute,
                steps=args.steps,
                max_frame_age_ms=args.max_frame_age_ms,
                metadata={
                    "robot": robot.metadata(),
                    "cameras": {view: camera.metadata for view, camera in cameras.items()},
                },
            )
        finally:
            print("Command transmission stopped; servo torque is retained on disconnect.")
    print(
        json.dumps(
            {
                key: report[key]
                for key in ("status", "completed_steps", "commands_sent", "inference_ms")
            },
            indent=2,
        )
    )
    print(f"Saved timing logs and native/actor RGB previews to {args.output}")


def run_episode(
    policy,
    robot,
    cameras,
    output: Path,
    *,
    execute=False,
    steps=None,
    max_frame_age_ms=100.0,
    metadata=None,
    clock=time.perf_counter_ns,
    sleep=time.sleep,
):
    """Use absolute 25 Hz slots; stop on a missed slot rather than send a catch-up burst.

    Sensor reads and writes are serialized. Frame age is measured from host arrival,
    not exposure. Hardware/USB latency is not duplicated by a software delay queue.
    """
    steps = policy.metadata["goal_spec"]["horizon"] if steps is None else steps
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not np.isfinite(max_frame_age_ms) or max_frame_age_ms <= 0:
        raise ValueError("max frame age must be finite and positive")
    if policy.control.fps != 25:
        raise ValueError("deployment requires a 25 Hz policy")
    output = Path(output)
    output.mkdir(parents=True)
    period_ns = round(1e9 / policy.control.fps)
    max_age_ns = round(max_frame_age_ms * 1e6)
    controller = JointTargetController(policy.control)
    codec = JointPolicyCodec(policy.control)
    session = {
        "schema_version": 1,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "mode": "execute" if execute else "read_only",
        "status": "starting",
        "requested_hz": policy.control.fps,
        "planned_steps": steps,
        "max_frame_age_ms": max_frame_age_ms,
        "policy": policy.metadata,
        "timing_note": "Monotonic host nanoseconds; frame age excludes exposure and pre-arrival buffering.",
        "software_command_delay_steps": 0,
        "metadata": metadata or {},
    }
    rows = []
    start = None
    try:
        initial = _vector(robot.read())
        low = np.r_[policy.control.joint_min_deg, policy.control.gripper_min]
        high = np.r_[policy.control.joint_max_deg, policy.control.gripper_max]
        if np.any(initial < low) or np.any(initial > high):
            raise ValueError("initial feedback is outside the policy's joint/opening bounds")
        controller.reset(initial[:5])
        history = np.tile(initial, (COMMAND_HISTORY_STEPS, 1)).astype(np.float32)
        session["initial_measured"] = initial.tolist()
        frames = _frames(cameras, clock, max_age_ns)
        # Warm up kernels without issuing a command or changing command history.
        policy.action(_images(frames), initial, history)
        for view, frame in frames.items():
            for suffix, rgb in (
                ("native", frame.rgb),
                ("actor", resize_rgb(frame.rgb).transpose(1, 2, 0)),
            ):
                path = output / f"{view}_{suffix}.png"
                if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                    raise OSError(f"could not save {path}")
        session["status"] = "running"
        (output / "session.json").write_text(json.dumps(session, indent=2) + "\n")
        with (output / "steps.jsonl").open("x", buffering=1) as log:
            start = clock()
            for step in range(steps):
                scheduled = start + step * period_ns
                sleep(max(0.0, (scheduled - clock()) / 1e9))
                row = {"step": step, "scheduled_ns": scheduled, "read_start_ns": clock()}
                try:
                    measured = _vector(robot.read())
                    row.update(read_end_ns=clock(), measured=measured.tolist())
                    frames = _frames(cameras, clock, max_age_ns)
                    row["command_history"] = history.tolist()
                    row["inference_start_ns"] = clock()
                    action = policy.action(_images(frames), measured, history)
                    row["inference_end_ns"] = clock()
                    command = controller.propose(codec.decode_action(action))
                    requested = np.r_[command.joint_target_deg, command.gripper_target]
                    row.update(action=np.asarray(action).tolist(), requested=requested.tolist())
                    now = clock()
                    row["frames"] = {
                        view: {
                            "number": frame.number,
                            "received_ns": frame.received_ns,
                            "age_at_command_ms": (now - frame.received_ns) / 1e6,
                            "device_timestamp_ms": frame.device_timestamp_ms,
                            "timestamp_domain": frame.timestamp_domain,
                        }
                        for view, frame in frames.items()
                    }
                    depth = frames["external"].depth
                    if depth is not None:
                        row["frames"]["external"].update(
                            depth_number=depth.number,
                            depth_timestamp_ms=depth.timestamp_ms,
                            depth_timestamp_domain=depth.timestamp_domain,
                        )
                    _check_ages(frames, now, max_age_ns)
                    if now >= scheduled + period_ns:
                        raise RuntimeError("25 Hz deadline missed before command emission")
                    if execute:
                        row["send_start_ns"] = clock()
                        sent = _vector(robot.send(requested))
                        row.update(send_end_ns=clock(), sent=sent.tolist())
                        # Advance only after a successful driver return, using what was sent.
                        controller.commit(sent[:5])
                        history[1] = history[0]
                        history[0] = sent
                    if clock() >= scheduled + period_ns:
                        raise RuntimeError("25 Hz deadline missed during command emission")
                except BaseException as error:
                    row["error"] = f"{type(error).__name__}: {error}"
                    raise
                finally:
                    row["end_ns"] = clock()
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    rows.append(row)
        session["status"] = "completed"
    except BaseException as error:
        session.update(
            status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            error=f"{type(error).__name__}: {error}",
        )
        raise
    finally:
        session["finished_at_utc"] = datetime.now(UTC).isoformat()
        session["elapsed_s"] = (clock() - start) / 1e9 if start is not None else 0.0
        session["completed_steps"] = sum("error" not in row for row in rows)
        session["commands_sent"] = sum("sent" in row for row in rows)
        for prefix in ("read", "inference", "send"):
            values = [
                (row[f"{prefix}_end_ns"] - row[f"{prefix}_start_ns"]) / 1e6
                for row in rows
                if f"{prefix}_end_ns" in row
            ]
            if values:
                session[f"{prefix}_ms"] = {
                    "median": float(np.median(values)),
                    "p95": float(np.percentile(values, 95)),
                    "max": float(np.max(values)),
                }
            times = [row[f"{prefix}_start_ns"] for row in rows if f"{prefix}_start_ns" in row]
            if len(times) > 1 and times[-1] > times[0]:
                session[f"{prefix}_hz"] = (len(times) - 1) * 1e9 / (times[-1] - times[0])
        session["frames"] = {}
        for view in CAMERAS:
            used = [row["frames"][view] for row in rows if "frames" in row]
            if used:
                ages = [frame["age_at_command_ms"] for frame in used]
                session["frames"][view] = {
                    "unique_frames_used": len({frame["number"] for frame in used}),
                    "age_p95_ms": float(np.percentile(ages, 95)),
                    "age_max_ms": max(ages),
                }
        (output / "session.json").write_text(json.dumps(session, indent=2) + "\n")
    return session


def _vector(value):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (6,) or not np.isfinite(value).all():
        raise ValueError("feedback and sent commands must contain six finite values")
    return value


def _frames(cameras, clock, max_age_ns):
    frames = {view: cameras[view].latest() for view in CAMERAS}
    now = clock()
    for view, frame in frames.items():
        if frame is None or not 0 <= now - frame.received_ns <= max_age_ns:
            raise RuntimeError(f"{view} camera frame is missing, stale, or has an invalid clock")
    return frames


def _check_ages(frames, now, max_age_ns):
    for view, frame in frames.items():
        if not 0 <= now - frame.received_ns <= max_age_ns:
            raise RuntimeError(f"{view} camera frame became stale before command emission")


def _images(frames):
    images = {view: frame.rgb for view, frame in frames.items()}
    depth = frames["external"].depth
    if depth is not None:
        images["external_depth"] = depth.metres
    return images


if __name__ == "__main__":
    main()
