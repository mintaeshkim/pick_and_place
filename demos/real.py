"""Record one real horizontal-grasp attempt per invocation. Only --execute sends targets."""

import argparse
import fcntl
import json
import os
import select
import shutil
import sys
import termios
import time
from contextlib import ExitStack
from dataclasses import asdict, replace
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from config import COMMAND_HISTORY_STEPS, HORIZONTAL_ROLL_OFFSET_DEG, SO101_GOAL_SPEC
from robot.cameras import (
    DEFAULT_EXTERNAL,
    WRIST_MODEL,
    RGBCamera,
    check_frame_ages,
    latest_frames,
    wrist_source,
)
from robot.control import ALL_JOINTS, HOME_POSE, JointPolicyCodec, JointTargetController
from robot.hardware import (
    HOME_MAX_TRAVEL_DEG,
    HomeTooFar,
    LeRobotLeader,
    LeRobotSO101,
    follower_port,
    home_robot,
    sudo_user,
)
from task.env import SO101_CONTROL
from task.observations import CAMERAS
from task.world import RENDER_SIZES

CONTROL = SO101_CONTROL
RETURN_CONTROL = replace(
    CONTROL,
    max_velocity_deg_s=tuple(min(v, 15) for v in CONTROL.max_velocity_deg_s),
    max_acceleration_deg_s2=tuple(min(a, 30) for a in CONTROL.max_acceleration_deg_s2),
)
HOME = np.array(HOME_POSE)
HOME[4] = HORIZONTAL_ROLL_OFFSET_DEG
QUOTAS = {"left": 5, "right": 5, "far": 5}  # Left/right as seen in external RGB.
ROOT = Path(__file__).resolve().parents[1] / "data/real-cube-15"
SCHEMA = "so101.fixed-frame-cube-leader-rgb.v1"
PERIOD = round(1e9 / CONTROL.fps)
MAX_AGE = 100_000_000
TAIL = 1 + int(np.ceil(0.5 * CONTROL.fps))  # 14 read-only observations span 520 ms.


def pose(device):
    value = np.asarray(device.read(), dtype=np.float64)
    if value.shape != (6,) or not np.isfinite(value).all() or not 0 <= value[5] <= 100:
        raise ValueError("Invalid feedback: expected five joint angles and gripper opening 0–100.")
    return value


def setup_pose(robot):
    """Never clip measured joints into range to authorize homing or manual return."""
    q = pose(robot)
    lo, hi = CONTROL.joint_min_deg, CONTROL.joint_max_deg
    outside = np.flatnonzero((q[:5] < lo) | (q[:5] > hi))
    if outside.size:
        details = "; ".join(
            f"{ALL_JOINTS[i]}={q[i]:.3f}° (allowed [{lo[i]:g}, {hi[i]:g}]°, home {HOME[i]:g}°)"
            for i in outside
        )
        raise ValueError(
            f"Follower outside configured joint limits: {details}. "
            "Stop and support the arm before turning motor power off. "
            "Reposition nearer home with torque off, restore power, then rerun --check."
        )
    return q


def check_start(leader, measured):
    if np.any(np.abs(measured - HOME) > [3, 3, 3, 3, 3, 5]):
        raise ValueError("Follower is not at horizontal home; clear the path and re-home.")
    if abs(leader[5] - measured[5]) > 8:
        raise ValueError(
            f"Match just the leader jaw opening to {measured[5]:.0f}/100 "
            f"(currently {leader[5]:.0f}); no arm angles to match."
        )


def action_for(leader, controller, codec):
    # Displacement from the last *issued* target, exactly as in the learned policy.
    n = codec.control.action_dim - 1
    arm = (leader[:n] - controller.target_deg[:n]) / codec.max_delta_deg[:n]
    grip = 2 * (leader[5] - CONTROL.gripper_min) / (CONTROL.gripper_max - CONTROL.gripper_min) - 1
    return np.clip(np.r_[arm, grip], -1, 1).astype(np.float32)


def check_deadline(now, due):
    if now >= due + PERIOD:
        raise RuntimeError("Missed a 25 Hz control slot; stopped without a catch-up command.")


def issue(robot, ctrl, codec, desired, frames, due, clock):
    """Both modes use the same limited command, fresh-camera and serial checks."""
    action = action_for(desired, ctrl, codec)
    target = ctrl.propose(codec.decode_action(action))
    requested = np.r_[target.joint_target_deg, target.gripper_target]
    begin = clock()
    check_frame_ages(frames, begin, MAX_AGE)
    check_deadline(begin, due)
    sent = np.asarray(robot.send(requested), dtype=np.float64)
    end = clock()
    check_deadline(end, due)
    if sent.shape != (6,) or not np.allclose(sent, requested, rtol=0, atol=1e-5):
        raise RuntimeError("Follower driver changed the limited target; stopped.")
    ctrl.commit(sent[:5])
    return {"action": action, "requested": requested, "sent": sent, "send_ns": (begin, end)}


def check_fresh(pairs):
    for view in CAMERAS:
        ids = [p[view].number for p in pairs]
        if any(b < a for a, b in pairwise(ids)) or len(set(ids)) < 0.90 * len(ids):
            raise RuntimeError(f"{view}: frame counter reset or too few fresh frames.")


def preflight(leader, robot, cameras, *, clock=time.perf_counter_ns, sleep=time.sleep):
    """Check both serial reads and both cameras together; no position commands."""
    pairs = []
    before = {v: c.received for v, c in cameras.items()}
    start = clock()
    for i in range(50):
        due = start + i * PERIOD
        sleep(max(0, due - clock()) / 1e9)
        pose(leader)
        measured = setup_pose(robot)
        pairs.append(latest_frames(cameras, clock, MAX_AGE))
        check_deadline(clock(), due)
    elapsed = (clock() - start) / 1e9
    check_fresh(pairs)
    fps = {v: (c.received - before[v]) / elapsed for v, c in cameras.items()}
    if min(fps.values()) < 25:
        raise RuntimeError(f"Camera input below 25 fps: {fps}")
    print("Read-only check passed; " + ", ".join(f"{v} {hz:.1f} fps" for v, hz in fps.items()))
    error = home_error(measured)
    status = "guided return needed" if error > HOME_MAX_TRAVEL_DEG else "inside auto-home range"
    print(f"Largest arm joint distance to home: {error:.2f}° ({status}).")


def capture(
    leader,
    robot,
    cameras,
    stop,
    *,
    limit=SO101_GOAL_SPEC.horizon,
    clock=time.perf_counter_ns,
    sleep=time.sleep,
):
    """Only called after motion opt-in. obs[t] precedes action[t]; no sends in the tail."""
    ctrl, codec = JointTargetController(CONTROL), JointPolicyCodec(CONTROL)
    observations, commands = [], []
    start = clock()
    held = 0
    history = None
    while held < TAIL:
        due = start + len(observations) * PERIOD
        sleep(max(0, due - clock()) / 1e9)
        check_deadline(clock(), due)
        acting = not held and len(commands) < limit and not stop()
        if not acting and not commands:
            return [], []  # Enter before the first tick: discard without sending anything.
        if acting:
            lead_begin = clock()
            desired = pose(leader)
            lead_end = clock()
        read_begin = clock()
        measured = pose(robot)
        read_end = clock()
        frames = latest_frames(cameras, clock, MAX_AGE)
        if history is None:
            check_start(desired, measured)
            ctrl.reset(measured[:5])
            # Pick up the follower from home without making the operator match five arm angles.
            offset = np.zeros(6)
            offset[:5] = measured[:5] - desired[:5]
            history = np.tile(measured, (COMMAND_HISTORY_STEPS, 1))
        observations.append(
            {
                "scheduled_ns": due,
                "follower_read_ns": (read_begin, read_end),
                "measured": measured,
                "command_history": history.copy(),
                "frames": frames,
            }
        )
        if acting:
            command = issue(robot, ctrl, codec, desired + offset, frames, due, clock)
            history[1:] = history[:-1].copy()
            history[0] = command["sent"]
            commands.append(
                {**command, "leader": desired, "leader_read_ns": (lead_begin, lead_end)}
            )
        else:
            held += 1
            check_deadline(clock(), due)
    check_fresh([o["frames"] for o in observations])
    if (
        observations[-1]["follower_read_ns"][1] - observations[len(commands)]["follower_read_ns"][1]
        < 500_000_000
    ):
        raise RuntimeError("Less than 0.5 s of release confirmation; take discarded.")
    return observations, commands


def pending(root):
    """Only committed, operator-accepted files occupy a quota slot; allow safe restarts."""
    remaining = []
    for side, count in QUOTAS.items():
        for n in range(1, count + 1):
            path = root / f"{side}-{n:02}.npz"
            if not path.exists():
                remaining.append((side, path))
                continue
            with np.load(path, allow_pickle=False) as z:
                meta = json.loads(z["metadata"].item())
                n_actions = meta["n_actions"]
                if not (
                    1 <= n_actions <= SO101_GOAL_SPEC.horizon
                    and meta["n_observations"] == n_actions + TAIL
                    and {
                        "sent",
                        "requested",
                        "action",
                        "measured",
                        "command_history",
                        "wrist_rgb",
                        "external_rgb",
                        "send_ns",
                    }
                    <= set(z.files)
                ):
                    raise ValueError(f"Incomplete episode: {path}")
                if (meta["schema"], meta["side"], meta["slot"], meta["outcome"]) != (
                    SCHEMA,
                    side,
                    path.stem,
                    "operator_success",
                ):
                    raise ValueError(f"Not a matching accepted episode: {path}")
    return remaining


def next_slot(remaining, side):
    return next((slot for slot in remaining if side is None or slot[0] == side), None)


def save(path, side, observations, commands, setup):
    """One atomic, lossless NPZ. Never encode on the control thread while it sends."""
    meta = {
        **setup,
        "schema": SCHEMA,
        "side": side,
        "object": "cube",
        "frame_inset_m": 0.20,
        "home_wrist_roll_deg": float(HOME[4]),
        "slot": path.stem,
        "outcome": "operator_success",
        "n_actions": len(commands),
        "n_observations": len(observations),
        "joint_order": ALL_JOINTS,
        "action_order": ALL_JOINTS,
        "leader_mapping": "raw leader; five arm axes relative to take start, jaw absolute",
        "units": "Measured/leader/requested/sent: five degrees, then opening 0–100; action: normalized.",
        "camera_order": CAMERAS,
        "control": asdict(CONTROL),
        "software_delay_steps": 0,
        "frame_timestamp_domain": {
            v: observations[0]["frames"][v].timestamp_domain for v in CAMERAS
        },
    }
    arrays = {"metadata": json.dumps(meta), **{k: [a[k] for a in commands] for k in commands[0]}}
    arrays.update({k: [o[k] for o in observations] for k in observations[0] if k != "frames"})
    for view in CAMERAS:
        frames = [o["frames"][view] for o in observations]
        arrays[f"{view}_frame_id"] = [f.number for f in frames]
        arrays[f"{view}_received_ns"] = [f.received_ns for f in frames]
        arrays[f"{view}_device_ms"] = [
            np.nan if f.device_timestamp_ms is None else f.device_timestamp_ms for f in frames
        ]
    with NamedTemporaryFile(dir=path.parent, prefix=".pending-", suffix=".tmp") as tmp:
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
            for key, value in arrays.items():
                with archive.open(f"{key}.npy", "w") as stream:
                    np.save(stream, np.asarray(value), allow_pickle=False)
            for view in CAMERAS:
                # Stream native frames without allocating a second episode-sized array.
                shape = (len(observations), *observations[0]["frames"][view].rgb.shape)
                with archive.open(f"{view}_rgb.npy", "w", force_zip64=True) as stream:
                    np.lib.format.write_array_header_2_0(
                        stream,
                        {
                            "descr": "|u1",
                            "fortran_order": False,
                            "shape": shape,
                        },
                    )
                    for o in observations:
                        stream.write(memoryview(o["frames"][view].rgb).cast("B"))
        tmp.flush()
        os.fsync(tmp.fileno())
        user = sudo_user()
        if user:
            os.fchown(tmp.fileno(), user.pw_uid, user.pw_gid)
        os.link(tmp.name, path)  # Atomic create, even a concurrent process cannot overwrite a take.


def enter_pressed():
    if select.select([sys.stdin], [], [], 0)[0]:
        if not sys.stdin.readline():
            raise EOFError("Terminal closed; stopped.")
        return True
    return False


def ask(prompt, choices=("", "q")):
    # A late/double Enter during motion or the read-only tail must not confirm the next phase.
    if sys.stdin.isatty():
        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    while True:
        answer = input(prompt).strip().lower()
        if answer in choices:
            return answer


def home_error(measured):
    return float(np.max(np.abs(measured[:5] - HOME[:5])))


def guide_return(leader, robot, cameras, stop, *, clock=time.perf_counter_ns, sleep=time.sleep):
    """Unrecorded manual return. Stop sending on Enter or entry into the automatic home envelope."""
    initial = setup_pose(robot)
    sleep(0.2)
    start = setup_pose(robot)
    if np.any(np.abs(start - initial) > (1, 1, 1, 1, 1, 2)):
        raise RuntimeError("Follower is moving before manual return; let it stop first.")
    if home_error(start) <= HOME_MAX_TRAVEL_DEG:
        return
    ctrl = JointTargetController(RETURN_CONTROL)
    ctrl.reset(start[:5])
    codec = JointPolicyCodec(ctrl.config)
    origin = pose(leader)
    print("RETURN (not recording): guide the empty arm toward home; Enter to pause.", flush=True)
    moving = False
    due = clock()
    while True:
        sleep(max(0, due - clock()) / 1e9)
        check_deadline(clock(), due)
        if stop():
            return
        measured = setup_pose(robot)
        if np.any(np.abs(measured[:5] - ctrl.target_deg) > 8):
            raise RuntimeError("Follower not tracking the manual return; stopped.")
        if home_error(measured) <= HOME_MAX_TRAVEL_DEG:
            return
        delta = pose(leader) - origin
        delta[5] = 0  # Keep the empty jaws at their starting opening throughout recovery.
        frames = latest_frames(cameras, clock, MAX_AGE)
        check_deadline(clock(), due)
        moving = moving or np.any(np.abs(delta[: codec.control.action_dim - 1]) > 1)
        if moving:
            command = issue(robot, ctrl, codec, start + delta, frames, due, clock)
            due = command["send_ns"][0] + PERIOD  # No catch-up burst while guiding the arm.
        else:
            due += PERIOD


def prepare_take(leader, robot, cameras, side):
    """Guide if far → checked auto-home → hold for object placement. No episode buffer here."""
    while True:
        measured = setup_pose(robot)
        outside = np.flatnonzero(np.abs(measured[:5] - HOME[:5]) > HOME_MAX_TRAVEL_DEG)
        if outside.size:
            axes = ", ".join(f"{ALL_JOINTS[i]} {measured[i]:.2f}→{HOME[i]:g}°" for i in outside)
            prompt = f"Outside {HOME_MAX_TRAVEL_DEG}° ({axes}). Enter for slow leader return"
        else:
            prompt = f"Within {HOME_MAX_TRAVEL_DEG}°. Enter to auto-home"
        if ask(f"HOLD: empty jaws and clear the entire path. {prompt}, q to quit: ") == "q":
            return False
        if outside.size:
            guide_return(leader, robot, cameras, enter_pressed)
            continue
        try:
            home_robot(
                robot,
                CONTROL,
                wrist_roll_deg=HOME[4],
                execute=True,
                check_ready=lambda: latest_frames(cameras, time.perf_counter_ns, MAX_AGE),
            )
        except HomeTooFar:  # Crossed the boundary since the prompt; no homing command was sent.
            print("Outside the home range again; returning to the stopped prompt.")
            continue
        while True:
            key = ask(
                f"HOLD at home: place the object {side}, set leader jaw about 30/100, clear hands. "
                "Enter to record, r to reset, q to quit: ",
                ("", "r", "q"),
            )
            if key == "q":
                return False
            if key == "r":
                break
            desired, measured = pose(leader), pose(robot)
            try:
                check_start(desired, measured)
            except ValueError as error:
                print(error)
            else:
                return True


def port_identity(path):
    path = Path(path).resolve()
    return path.with_name(path.name.removeprefix("tty.").removeprefix("cu."))


def run(args):
    remaining = pending(args.output)
    print(
        "Accepted: "
        + ", ".join(f"{s} {n - sum(r[0] == s for r in remaining)}/{n}" for s, n in QUOTAS.items())
    )
    slot = next_slot(remaining, args.side)
    if not (args.execute or args.check):
        print(f"Next attempt: {slot[1].stem}." if slot else "Requested quota complete.")
        print("Preview only. No devices opened or files written.")
        return
    if args.execute and slot is None:
        print("Requested quota complete; no devices opened.")
        return
    # Never open the known follower as a leader: the leader driver disables torque on connect.
    try:
        known_follower = follower_port()
    except RuntimeError:
        if not args.port:
            raise
        known_follower = None
    port = args.port or known_follower
    if port_identity(port) == port_identity(args.leader_port):
        raise ValueError("Leader and follower must be different physical ports.")
    if known_follower and port_identity(known_follower) == port_identity(args.leader_port):
        raise ValueError("The supplied leader port belongs to the lab follower.")
    wrist = args.wrist or wrist_source()
    if not wrist.startswith("uvc:"):
        raise ValueError(
            "Wrist must be the wrist UVC camera; external is selected by RealSense serial."
        )
    print(f"Leader {args.leader_port}; follower {port}; wrist {wrist}; external {args.external}.")
    print(
        "Support the follower during connection. Empty jaws, clear path, power switch in reach. "
        "No collision checking. Ctrl+C stops commands; follower torque is retained.",
        flush=True,
    )
    with ExitStack() as stack:
        if args.execute:
            if not args.output.exists():
                args.output.mkdir(parents=True)
                user = sudo_user()
                if user:
                    os.chown(args.output, user.pw_uid, user.pw_gid)
            fd = os.open(args.output, os.O_RDONLY)
            stack.callback(os.close, fd)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            remaining = pending(args.output)
            slot = next_slot(remaining, args.side)
            if slot is None:
                print("Requested quota complete; no devices opened.")
                return
            side, path = slot
            raw_bytes = (SO101_GOAL_SPEC.horizon + TAIL) * sum(
                3 * h * w for h, w in RENDER_SIZES.values()
            )
            if shutil.disk_usage(args.output).free < raw_bytes + 32 * 1024**2:
                raise OSError("Not enough disk space for a full lossless episode.")
            print(f"One attempt: {path.stem} (goal: {QUOTAS[side]} {side}).")
        cameras = {
            v: stack.enter_context(RGBCamera(src, RENDER_SIZES[v]))
            for v, src in zip(CAMERAS, (wrist, args.external), strict=True)
        }
        if sys.platform == "darwin" and cameras["wrist"].metadata.get("name") != WRIST_MODEL:
            raise ValueError(
                "Wrist USB index is not the lab wrist camera; check deploy.py devices."
            )
        deadline = time.monotonic() + 5
        while any(c.latest() is None for c in cameras.values()):
            if time.monotonic() >= deadline:
                raise RuntimeError("Two-camera startup timed out.")
            time.sleep(0.01)
        leader = stack.enter_context(LeRobotLeader(args.leader_port, args.leader_id))
        robot = stack.enter_context(
            LeRobotSO101(port, args.robot_id, disable_torque_on_disconnect=False)
        )
        preflight(leader, robot, cameras)
        if args.check:
            return
        setup = {
            "leader_id": args.leader_id,
            "leader_port": args.leader_port,
            "leader_calibration": json.loads(leader.arm.calibration_fpath.read_text()),
            "follower": robot.metadata(),
            "cameras": {v: c.metadata for v, c in cameras.items()},
        }
        if not prepare_take(leader, robot, cameras, side):
            return
        print("RECORDING. Enter after release to stop early; otherwise stops at 10 s.", flush=True)
        setup["started_utc"] = datetime.now(UTC).isoformat()
        observations, commands = capture(leader, robot, cameras, enter_pressed)
        if not commands:
            print(f"No action recorded; {path.stem} not saved. Exiting.")
            return
        answer = ask(
            "HOLD. Lifted, gently released fully inside, no jaw contact, stable 0.5 s? "
            "Enter saves SUCCESS and exits; r or q discards and exits: ",
            ("", "r", "q"),
        )
        if answer:
            print(f"Discarded {path.stem}; slot still available. Exiting.")
            return
        save(path, side, observations, commands, setup)
        total = sum(QUOTAS.values())
        print(
            f"Saved {path} ({len(commands)} actions). "
            f"Accepted {total - len(remaining) + 1}/{total}. Exiting; no return motion.",
            flush=True,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--execute",
        action="store_true",
        help="prepare and record ONE attempt; exit after saving or discarding",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="check joint bounds, distance to home and both RGB views; send no position targets",
    )
    parser.add_argument("--leader-port", help="explicit serial port of the passive leader")
    parser.add_argument("--leader-id", default="my_leader")
    parser.add_argument("--port", help="follower port (default: lab follower USB serial)")
    parser.add_argument("--robot-id", default="my_follower")
    parser.add_argument("--wrist", help="wrist uvc:INDEX (default: auto-detect lab wrist)")
    parser.add_argument("--external", default=DEFAULT_EXTERNAL, help="realsense:SERIAL")
    parser.add_argument(
        "--side",
        choices=QUOTAS,
        help="record one attempt on this side (default: next unfilled slot)",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT, help="dataset directory; safe to resume"
    )
    args = parser.parse_args(argv)
    if (args.execute or args.check) and not args.leader_port:
        parser.error("--leader-port is required to open hardware")
    if not args.external.startswith("realsense:") or not args.external.partition(":")[2]:
        parser.error("--external must specify a RealSense SDK serial")
    if args.execute and not sys.stdin.isatty():
        parser.error("--execute requires an interactive terminal")
    run(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Stopped. No further targets; follower torque retained.") from None
    except (RuntimeError, ValueError, OSError, EOFError, ImportError) as error:
        raise SystemExit(f"Stopped: {error}") from None
