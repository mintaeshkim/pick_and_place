"""Run a frozen RGB or RGB-D policy at 25 Hz; --execute enables joint target transmission."""

import argparse
import json
import subprocess
import sys
import time
from contextlib import ExitStack
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import torch

from config import COMMAND_HISTORY_STEPS, ControlConfig
from rl.policy import VisionJointPolicy
from robot.cameras import WRIST_MODEL, RGBCamera, mac_usb_cameras, wrist_source
from robot.control import JointPolicyCodec, JointTargetController
from robot.diagnosis import save_diagnosis
from robot.hardware import LeRobotSO101, follower_port, home_robot, sudo_user
from task.observations import CAMERAS, resize_rgb

STOP_MESSAGE = "Command transmission stopped; servo torque is retained on disconnect."
ROOT = Path(__file__).resolve().parent
DEFAULT_POLICY = ROOT / "data/deployment/visual_actor_870000_placement97pct.pt"
DEFAULT_EXTERNAL = "realsense:231522073036"
CHECK_STEPS = 125
SHORT_MOTION_STEPS = {"test": 25, "diagnose": 50}


def _new_log_dir(path):
    """Never reuse a session. Even under sudo its directories stay removable by the user."""
    user = sudo_user()
    if user is None:
        path.mkdir(parents=True)
        return
    owner = {"user": user.pw_uid, "group": user.pw_gid, "extra_groups": []}
    path = path.absolute()
    subprocess.run(["/bin/mkdir", "-p", str(path.parent)], check=True, **owner)
    subprocess.run(["/bin/mkdir", str(path)], check=True, **owner)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "stage",
        nargs="?",
        choices=("devices", "check", "test", "diagnose", "run"),
        help="list devices, check without motion (default), test for 1 s, record a 2 s grasp, or run an episode",
    )
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--wrist", help="uvc:INDEX or realsense:SERIAL")
    parser.add_argument("--external", help="uvc:INDEX or realsense:SERIAL")
    parser.add_argument("--port", help="follower serial port (lab adapter detected by USB serial)")
    parser.add_argument("--robot-id", default="my_follower")
    parser.add_argument(
        "--output",
        type=Path,
        help="new session directory; stages default to a fresh runs/hardware folder",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, help="default: the policy's episode horizon")
    parser.add_argument("--max-frame-age-ms", type=float, default=100)
    parser.add_argument("--execute", action="store_true", help="send targets; otherwise read only")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--home",
        action="store_true",
        help="return to the start pose before the policy; without --execute, preview only",
    )
    mode.add_argument(
        "--home-only",
        action="store_true",
        help="preview or execute homing and exit; no cameras or policy needed",
    )
    args = parser.parse_args((sys.argv[1:] if argv is None else argv) or ["check"])
    if args.stage and (args.steps is not None or args.home_only or args.home):
        parser.error("stages set their own steps and homing; omit --steps, --home-only and --home")
    if args.stage and args.execute != (args.stage in (*SHORT_MOTION_STEPS, "run")):
        parser.error(
            "test, diagnose and run require --execute; devices and check never allow motion"
        )
    if not 0 < args.max_frame_age_ms < float("inf"):
        parser.error("--max-frame-age-ms must be finite and positive")
    if args.stage and args.max_frame_age_ms > 100:
        parser.error("the maximum frame age for a deployment stage is 100 ms")
    if args.stage == "devices":
        cameras = mac_usb_cameras()
        for index, name in cameras.items():
            if name == WRIST_MODEL:
                print(f"uvc:{index}  {name} (wrist)")
            elif "realsense" in name.casefold():
                print(f"uvc:{index}  {name} (RealSense USB entry)")
        if WRIST_MODEL not in cameras.values():
            print(f"Wrist: {WRIST_MODEL} not found on USB.")
        print(f"Configured external: {args.external or DEFAULT_EXTERNAL} (verified on capture)")
        return
    if args.output and args.output.exists():
        parser.error("--output must be a new directory")
    if args.home_only and args.steps is not None:
        parser.error("--steps counts policy steps and does not apply to --home-only")
    if args.home_only or args.home:
        print("Homing: use a stationary, empty gripper and a clear path; no collision checking.")
    if args.home_only:
        control = (
            VisionJointPolicy.load(args.policy, args.device).control
            if args.policy else ControlConfig()
        )
        args.port = args.port or follower_port()
        if args.output:
            _new_log_dir(args.output)
        report = {}
        with LeRobotSO101(args.port, args.robot_id, disable_torque_on_disconnect=False) as robot:
            try:
                home_robot(robot, control, execute=args.execute, report=report)
            finally:
                result = json.dumps(report, indent=2)
                print(result)
                print(STOP_MESSAGE)
                if args.output:
                    (args.output / "homing.json").write_text(result + "\n")
        return
    if args.stage:
        args.policy = args.policy or DEFAULT_POLICY
        args.external = args.external or DEFAULT_EXTERNAL
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        args.output = args.output or ROOT / "runs/hardware" / f"{stamp}_{args.stage}"
        _new_log_dir(args.output)  # Reserve before touching hardware.
        print(f"Session: {args.output}", flush=True)
        result = {
            "stage": args.stage,
            "phase": "discovery",
            "policy": str(args.policy),
            "auto_wrist": args.wrist is None,
        }
        recording = [] if args.stage == "diagnose" else None
        try:
            args.wrist = args.wrist or wrist_source()
            args.port = args.port or follower_port()
            if args.wrist == args.external:
                raise ValueError("wrist and external must refer to distinct cameras")
            result.update(
                wrist=args.wrist, external=args.external, port=args.port, robot_id=args.robot_id
            )
            print(
                f"Wrist: {args.wrist}; external: {args.external}; follower: {args.port} ({args.robot_id})"
            )
            print(
                "Support the arm during connection. Motion requires an empty gripper and a clear path; no collision checking.",
                flush=True,
            )
            _policy_session(args, result, recording)
            result["status"] = "completed"
        except (Exception, KeyboardInterrupt) as error:
            result.update(
                status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                error=f"{type(error).__name__}: {error}",
            )
            raise
        finally:
            try:
                if recording is not None:
                    result["diagnostic_frames"] = len(recording)
                if recording:  # The robot and camera contexts have already closed, even on abort.
                    save_diagnosis(args.output / "motion", recording)
            except (Exception, KeyboardInterrupt) as error:
                result["diagnostic_error"] = f"{type(error).__name__}: {error}"
                if result["status"] == "completed":
                    result.update(
                        phase="diagnostic export",
                        status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                        error=result["diagnostic_error"],
                    )
                    raise
                print(f"Diagnostic export also failed: {error}", file=sys.stderr)
            finally:
                (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        return
    if not (args.policy and args.wrist and args.external and args.port and args.output):
        parser.error(
            "choose check/test/diagnose/run, or specify --policy, --wrist, --external, --port and --output"
        )
    if args.wrist == args.external:
        parser.error("wrist and external must refer to distinct cameras")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    _policy_session(args, {})


def _policy_session(args, result, recording=None):
    result["phase"] = "policy load"
    torch.set_num_threads(1)
    policy = VisionJointPolicy.load(args.policy, args.device)
    if policy.metadata.get("goal_mask"):
        raise ValueError(
            "This policy needs a reset-time external goal mask; the live runner currently supplies camera images only. No robot was opened."
        )
    print(
        f"Policy step {policy.metadata['training_step']:,}; 25 Hz; mode: {'execute' if args.execute else 'read only'}."
    )
    result["phase"] = "camera startup"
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
        if result.get("auto_wrist") and wrist_source() != args.wrist:
            raise RuntimeError("Wrist camera ID changed during setup. Check USB and retry.")
        if args.stage:
            _frames(cameras, time.perf_counter_ns, round(args.max_frame_age_ms * 1e6))
        result["phase"] = "robot connection"
        robot = stack.enter_context(
            LeRobotSO101(args.port, args.robot_id, disable_torque_on_disconnect=False)
        )
        try:
            metadata = {
                "robot": robot.metadata(),
                "cameras": {v: c.metadata for v, c in cameras.items()},
            }
            if args.stage:
                result["phase"] = "preflight"
                preflight(
                    policy,
                    robot,
                    cameras,
                    args.output / "check",
                    metadata,
                    args.max_frame_age_ms,
                    result,
                )
                if args.stage == "check":
                    return
                print(
                    "Preflight passed. Homing on a user-cleared path, then starting the policy.",
                    flush=True,
                )
            result["phase"] = "episode"
            output = args.output / "motion" if args.stage else args.output
            report = run_episode(
                policy,
                robot,
                cameras,
                output,
                execute=args.execute,
                home=bool(args.stage) or args.home,
                steps=SHORT_MOTION_STEPS.get(args.stage, args.steps),
                max_frame_age_ms=args.max_frame_age_ms,
                metadata=metadata,
                recording=recording,
            )
        finally:
            print(STOP_MESSAGE)
    summary = {
        k: report[k]
        for k in (
            "status",
            "completed_steps",
            "commands_sent",
            "policy_commands_sent",
            "send_hz",
            "inference_ms",
            "tracking_next_read",
        )
        if k in report
    }
    result["episode"] = summary
    print(json.dumps(summary, indent=2))
    print(f"Saved timing logs and native/actor RGB previews to {output}")


def preflight(policy, robot, cameras, output, metadata, max_age_ms, result):
    """Measure the actual two streams and actor in the same connection used for motion."""
    counts = {v: c.received for v, c in cameras.items()}
    start = time.monotonic()
    check = run_episode(
        policy,
        robot,
        cameras,
        output,
        execute=False,
        home=True,
        steps=CHECK_STEPS,
        max_frame_age_ms=max_age_ms,
        metadata=metadata,
    )
    elapsed = time.monotonic() - start
    hz = check["read_hz"]
    views = {
        v: {**check["frames"][v], "received_hz": (c.received - counts[v]) / elapsed}
        for v, c in cameras.items()
    }
    result["preflight"] = {"read_hz": hz, "frames": views, "commands_sent": check["commands_sent"]}
    print(
        f"Read-only: {check['completed_steps']}/{CHECK_STEPS} steps, {hz:.2f} Hz; "
        f"commands sent: {check['commands_sent']}"
    )
    for v, f in views.items():
        print(
            f"  {v}: {f['received_hz']:.1f} fps; frame age p95/max "
            f"{f['age_p95_ms']:.1f}/{f['age_max_ms']:.1f} ms"
        )
    if (
        check["status"] != "completed"
        or check["completed_steps"] != CHECK_STEPS
        or check["commands_sent"] != 0
        or not 24 <= hz <= 26
    ):
        raise RuntimeError("Preflight failed: expected 125 read-only steps at 25 Hz.")
    for v, f in views.items():
        if not (
            f["received_hz"] >= 25
            and f["unique_frames_used"] >= 0.9 * CHECK_STEPS
            and f["age_max_ms"] <= max_age_ms
        ):
            raise RuntimeError(
                f"Preflight failed: {v} needs >=25 fresh fps, new frames on "
                f">=90% of ticks and frame age <={max_age_ms:g} ms. Check USB."
            )
    print(f"PASS. Policy input previews and timing: {output}", flush=True)


def run_episode(
    policy,
    robot,
    cameras,
    output: Path,
    *,
    execute=False,
    home=False,
    steps=None,
    max_frame_age_ms=100.0,
    metadata=None,
    recording=None,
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
    if recording is not None and steps > SHORT_MOTION_STEPS["diagnose"]:
        raise ValueError("a grasp recording is limited to 50 policy steps")
    if not np.isfinite(max_frame_age_ms) or max_frame_age_ms <= 0:
        raise ValueError("max frame age must be finite and positive")
    if policy.control.fps != 25:
        raise ValueError("deployment requires a 25 Hz policy")
    output = Path(output)
    _new_log_dir(output)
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
        if home:
            session["homing"] = {}
            home_robot(
                robot,
                policy.control,
                execute=execute,
                report=session["homing"],
                check_ready=lambda: _frames(cameras, clock, max_age_ns),
                clock=clock,
                sleep=sleep,
            )
            # Seed the controller and policy history from actual feedback, not the home command.
            initial = _vector(session["homing"]["final_measured"])
        else:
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
                    if recording is not None:
                        # Each published RGB array is owned by its frame. Keep the actor's pair;
                        # no second poll, pixel copy, video encoding or media I/O in the loop.
                        row["diagnostic_frame"] = len(recording)
                        recording.append((row, frames["wrist"].rgb, frames["external"].rgb))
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
        policy_commands = sum("sent" in row for row in rows)
        session["commands_sent"] = policy_commands
        if home:
            session["policy_commands_sent"] = policy_commands
            session["commands_sent"] += session.get("homing", {}).get("commands_sent", 0)
        # Feedback precedes the send in each tick. Never grade a send against its own earlier read.
        pairs = [
            (prev["sent"], row["measured"])
            for prev, row in pairwise(rows)
            if "sent" in prev and "measured" in row
        ]
        if pairs:
            sent, measured = np.asarray(pairs).transpose(1, 0, 2)
            error = np.abs(measured - sent)
            session["tracking_next_read"] = {
                "pairs": len(pairs),
                "arm_mae_deg": float(error[:, :5].mean()),
                "arm_max_deg": float(error[:, :5].max()),
                "gripper_mae_opening_units": float(error[:, 5].mean()),
            }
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
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, RuntimeError, ValueError, ImportError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Stopped: {error}") from None
