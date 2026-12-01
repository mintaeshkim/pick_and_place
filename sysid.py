"""Camera-free SO-101 system identification. No hardware access without --execute."""

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from shlex import quote
from time import sleep

from robot.sysid import (
    AXES,
    CAPTURE_SCHEMA,
    COMMAND_HZ,
    DEFAULT_JOINTS,
    EXCLUDED_NEAR,
    FEEDBACK_HZ,
    FINISHED_TRIAL,
    HOME,
    WEAK_RESPONSE,
    GripperSweep,
    amplitudes,
    gripper_sweeps,
    measure_trial,
    protocol,
    units,
)


def timestamp():
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")


def collect(folder, port, robot_id, plan, *, resume=None):
    from config import LEGACY_XML, SYSID_XML
    from robot.control import ALL_JOINTS, HOME_POSE
    from robot.hardware import LeRobotSO101, follower_port, home_robot
    from robot.sysid_fit import rig_identity, save_json, xml_signature
    from task.env import SO101_CONTROL
    from task.world import World

    # Check analysis dependencies and the actual scene *before* connecting/enabling torque.
    wide = isinstance(plan[0], GripperSweep)
    if wide and plan != gripper_sweeps():
        raise ValueError("refusing an unrecognized gripper-speed trajectory")
    robot_xml = SYSID_XML if wide else LEGACY_XML
    World(SO101_CONTROL, 1, 1, render_enabled=False, robot_xml=robot_xml).close()
    joints = list(dict.fromkeys(t.axis for t in plan))
    if resume and (
        folder.resolve().is_relative_to(resume.source)
        or (port, robot_id, plan) != (resume.meta["port"], resume.meta["robot_id"], resume.plan)
    ):
        raise ValueError("resume requires a separate output and the original follower and plan")
    folder.mkdir(parents=True, exist_ok=False)
    meta = {
        "schema": CAPTURE_SCHEMA,
        "unloaded": True,
        "joints": joints,
        "started_utc": timestamp(),
        "capture_status": "incomplete",
        "stage": "connect",
        "robot_id": robot_id,
        "joint_order": ALL_JOINTS,
        "home": HOME_POSE,
        "command_hz": COMMAND_HZ,
        "feedback_target_hz": FEEDBACK_HZ,
        "trials": [asdict(t) for t in plan],
        "xml_sha256": xml_signature(robot_xml),
        "homing": {},
        "return_checks": list(resume.checks) if resume else [],
    }
    if wide:
        meta["protocol"] = "gripper_speed_v1"
    first = len(meta["return_checks"])
    if resume:
        meta["resume"] = {
            "source": str(resume.source),
            "retained_trials": first,
            "retained_io_sha256": hashlib.sha256(resume.raw_prefix).hexdigest(),
        }
    print(f"Session: {folder.resolve()}", flush=True)
    print(
        f"Unloaded: {', '.join(joints)}; {len(plan) - first} trials to measure, one joint at a time.",
        flush=True,
    )
    print(
        "Support the arm during connection. Empty jaws, clear path, power switch within reach. "
        "No collision checking. Ctrl+C stops new commands; disconnect retains torque.",
        flush=True,
    )

    def checkpoint():
        tmp = folder / "session.tmp"
        save_json(tmp, meta)
        tmp.replace(folder / "session.json")

    try:
        checkpoint()
        meta["port"] = port or follower_port()
        with (folder / "io.jsonl").open("xb") as raw:
            if resume:
                raw.write(resume.raw_prefix)
        follower = LeRobotSO101(meta["port"], robot_id, disable_torque_on_disconnect=False)
        if resume and rig_identity(follower.metadata()) != rig_identity(resume.meta["hardware"]):
            raise ValueError(
                "follower calibration or driver settings changed; refusing to home or resume"
            )
        with (
            (folder / "io.jsonl").open("a", buffering=1, encoding="utf-8") as log,
            follower as robot,
        ):
            meta.update(hardware=robot.metadata(), stage="homing")
            if resume and rig_identity(meta["hardware"]) != rig_identity(resume.meta["hardware"]):
                raise ValueError(
                    "connected follower differs from the saved rig; refusing to home or resume"
                )
            checkpoint()
            print(
                "Follower connected. Clear hands now; homing starts in 3 seconds (Ctrl+C to cancel).",
                flush=True,
            )
            sleep(3)
            home_robot(robot, SO101_CONTROL, execute=True, report=meta["homing"])
            if (resume or wide) and meta["homing"].get("status") != "completed":
                raise RuntimeError("fresh homing did not confirm the measured home pose; stopping")
            meta["stage"] = "measurement"
            checkpoint()

            def emit(row):
                log.write(json.dumps(row, allow_nan=False) + "\n")

            for index in range(first, len(plan)):
                trial = plan[index]
                description = (
                    f"gripper 30 -> {trial.high:g} -> {trial.low:g} -> 30"
                    if wide
                    else f"{trial.axis} {trial.delta:+g}"
                )
                print(
                    f"[{index + 1}/{len(plan)}] {description} ({trial.split})",
                    flush=True,
                )
                meta["active_trial"] = index
                result = {"trial": index, "status": "not_reached"}
                meta["return_checks"].append(result)
                measure_trial(robot, trial, index, emit, return_report=result)
                if result["status"] == EXCLUDED_NEAR:
                    print(
                        f"  Excluded: start {result['measured_start']:.2f}, target "
                        f"{result['commanded_target']:g} (gap {result['start_gap']:.2f} "
                        f"{result['unit']}); no excursion sent.",
                        flush=True,
                    )
                elif result["status"] == WEAK_RESPONSE:
                    print(
                        f"  Recorded: {result['reason']}; keeping the trace and continuing.",
                        flush=True,
                    )
                checkpoint()
        meta.update(capture_status="completed", stage="disconnected")
    except BaseException as exc:
        meta.update(
            capture_status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        retained = sum(c["status"] in FINISHED_TRIAL for c in meta["return_checks"])
        retry = folder if meta["stage"] == "measurement" else resume.source if resume else None
        if retry is not None and retained < len(plan):
            print(
                f"After clearing the fault, preview the remaining trials (no motion):\n"
                f"  python sysid.py --resume {quote(str(retry.resolve()))}",
                flush=True,
            )
        raise
    finally:
        checkpoint()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--execute", action="store_true", help="home and move the calibrated follower"
    )
    mode.add_argument(
        "--analyze", type=Path, metavar="SESSION", help="refit saved data; no devices"
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--resume",
        type=Path,
        metavar="SESSION",
        help="reuse verified trials from a stopped session; preview unless --execute",
    )
    source.add_argument(
        "--gripper-speed",
        action="store_true",
        help="measure wide, unloaded opening/closing strokes; fit speeds only at fixed 40 ms",
    )
    source.add_argument(
        "--joints",
        nargs="+",
        choices=(*AXES, "all"),
        help="one or more joints in order, or all; default: shoulder_pan gripper",
    )
    parser.add_argument("--port", help="default: the lab follower USB adapter")
    parser.add_argument("--robot-id", help="default: my_follower (resume uses the original ID)")
    parser.add_argument(
        "--output", type=Path, help="new directory; existing results are never replaced"
    )
    args = parser.parse_args(argv)
    if args.analyze is not None and (args.joints or args.resume or args.gripper_speed):
        parser.error("--analyze reads the protocol from a completed session; omit capture options")
    resume = None
    if args.resume is not None:
        from robot.sysid_fit import load_resume

        resume = load_resume(args.resume)
        port, robot_id = resume.meta["port"], resume.meta["robot_id"]
        if args.port not in (None, port) or args.robot_id not in (None, robot_id):
            parser.error("--resume cannot change the saved port or robot ID")
        plan = resume.plan
        first = len(resume.checks)
        trial = plan[first]
        print(
            f"Verified {first}/{len(plan)} finished trials; {len(plan) - first} remaining. "
            f"Next [{first + 1}/{len(plan)}]: {trial.axis} {trial.delta:+g} ({trial.split}).",
            flush=True,
        )
        if not args.execute:
            print(
                "Preview only: no devices opened or files written. Add --execute to re-home and resume."
            )
            return
    elif args.analyze is None:
        port, robot_id = args.port, args.robot_id or "my_follower"
        joints = tuple(AXES) if args.joints == ["all"] else (args.joints or DEFAULT_JOINTS)
        try:
            plan = gripper_sweeps() if args.gripper_speed else protocol(joints)
        except ValueError as exc:
            parser.error(str(exc))
        if not args.execute:
            seconds = sum(len(list(t.trajectory())) for t in plan) / COMMAND_HZ
            print(
                f"Preview only: no devices opened and no files written. {len(plan)} trials, "
                f"~{seconds:.0f} s excluding homing/fitting; 25 Hz commands, up to 100 Hz feedback."
            )
            if args.gripper_speed:
                print(
                    "  Empty gripper (0=closed, 100=open), arm held at home. Three repeats each:"
                    "\n  fit 30 -> 90 -> 10 -> 30; validate 30 -> 80 -> 20 -> 30."
                    "\n  Only opening/closing speed is fitted; all gains and the 40 ms queue stay fixed."
                )
            else:
                for joint in joints:
                    first, second, unseen = amplitudes(joint)
                    print(
                        f"  {joint}: home {HOME[AXES[joint]]:g}, fit +{first}, -{first}, +{second}, -{second}; "
                        f"validate ±{unseen} ({units(joint)})"
                    )
            print(
                "A distant stall or unsafe return stops the session. Remove objects, keep hands clear "
                "and the power switch accessible, then use --execute."
            )
            return
    from robot.sysid_fit import analyze

    if args.execute:
        session = args.output or (
            resume.source.parent / f"{timestamp()}_resume"
            if resume
            else Path("runs/sysid")
            / (timestamp() + ("_gripper_speed" if args.gripper_speed else ""))
        )
        collect(session, port, robot_id, plan, resume=resume)
        output = session / "fit"
    else:
        session = args.analyze
        output = args.output or session / f"refit_{timestamp()}"
    print(f"Offline analysis: {output.resolve()}", flush=True)
    result = analyze(session, output)
    if "gripper_speed" in result:
        speed = result["gripper_speed"]
        print(
            f"Speed-only fit: {speed['status']}; opening {speed['opening_units_s']:.1f}, "
            f"closing {speed['closing_units_s']:.1f} opening units/s; delay fixed at 40 ms."
        )
        for leg, error in speed["validation_rmse"].items():
            print(
                f"Held-out {leg} RMSE: {error['original']:.2f} -> {error['speed_limited']:.2f} opening units."
            )
        print(
            "Saved candidate.json, report.json and gripper_speed.png. No model or firmware changed."
        )
        return
    for axis, setting in result.items():
        if "at_nominal_delay" not in setting:
            print(f"{axis}: {setting['status']} — {setting['reason']}; no gains fitted.")
            continue
        fixed = setting["at_nominal_delay"]
        valid, gains = fixed["validation_rmse"], fixed["fitted"]
        print(
            f"{axis} at {gains['delay_ms']} ms: {fixed['status']}, Kp={gains['kp']:.3f}, Kd={gains['kd']:.3f}; "
            f"held-out RMSE {valid['nominal']:.3f} → {valid['fitted']:.3f}; "
            f"freely fitted delay: {setting['fitted']['delay_ms']} ms ({setting['status']})"
        )
    print(
        "Saved candidate.json, report.json and plots for fitted axes. No fit was applied to XML or firmware."
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted; no further targets will be sent.")
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        sys.exit(f"Stopped: {error}")
