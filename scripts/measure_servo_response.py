"""Run small, FK-checked SO-101 step responses. Dry-run unless --execute is present."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from pick_and_place.so101.config import ControlConfig
from pick_and_place.so101.contracts import ARM_JOINTS
from pick_and_place.so101.env import ALL_JOINTS, build_model
from pick_and_place.so101.hardware import LeRobotSO101
from pick_and_place.so101.kinematics import MujocoPathChecker
from pick_and_place.so101.measurements import (
    HardwareProfile,
    ResponseMetrics,
    analyze_step_response,
)


def collect_response(robot: LeRobotSO101, target: np.ndarray, duration_s: float, sample_hz: int):
    start = robot.read()
    start_time = time.perf_counter()
    robot.send(target)
    times, states = [], []
    while True:
        state = robot.read()
        elapsed = time.perf_counter() - start_time
        times.append(elapsed)
        states.append(state)
        if elapsed >= duration_s:
            break
        time.sleep(max(0.0, len(times) / sample_hz - elapsed))
    return start, np.asarray(times), np.asarray(states)


def return_to_start(robot: LeRobotSO101, start: np.ndarray, timeout_s: float) -> None:
    robot.send(start)
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if np.max(np.abs(robot.read() - start)) < 0.5:
            return
        time.sleep(0.05)
    raise TimeoutError("robot did not return to the starting pose")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True)
    parser.add_argument("--robot-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--joints", nargs="+", choices=ARM_JOINTS, default=list(ARM_JOINTS))
    parser.add_argument("--step-deg", type=float, default=3.0)
    parser.add_argument("--gripper-step", type=float, default=15.0)
    parser.add_argument("--duration-s", type=float, default=1.5)
    parser.add_argument("--sample-hz", type=int, default=30)
    parser.add_argument("--skip-gripper", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    print(f"Plan: ±{args.step_deg}° on {args.joints}; gripper ±{args.gripper_step} unless skipped.")
    if not args.execute:
        print("Dry run only. Re-run with --execute after clearing the workspace.")
        return
    if input("Clear the workspace and type MOVE to enable physical motion: ").strip() != "MOVE":
        raise SystemExit("Motion cancelled")

    config = ControlConfig()
    checker = MujocoPathChecker(build_model(), config)
    joint_metrics: dict[str, list[ResponseMetrics]] = {joint: [] for joint in args.joints}
    gripper_metrics: list[ResponseMetrics] = []
    raw_rows = []

    with LeRobotSO101(args.port, args.robot_id) as robot:
        initial_pose = robot.read()
        print(dict(zip(ALL_JOINTS, initial_pose, strict=True)))
        initial_check = checker.check_path(
            initial_pose[:5], initial_pose[:5], initial_pose[5], initial_pose[5]
        )
        if not initial_check.safe:
            raise RuntimeError(
                f"measured pose disagrees with FK safety model: {initial_check.reason}"
            )

        experiments = [(joint, direction) for joint in args.joints for direction in (-1, 1)]
        if not args.skip_gripper:
            experiments.extend([("gripper", -1), ("gripper", 1)])

        for trial_index, (joint, direction) in enumerate(experiments):
            start = robot.read()
            target = start.copy()
            axis = ALL_JOINTS.index(joint)
            step = args.gripper_step if joint == "gripper" else args.step_deg
            target[axis] += direction * step
            if joint == "gripper":
                target[axis] = np.clip(target[axis], config.gripper_min, config.gripper_max)
            else:
                target[axis] = np.clip(
                    target[axis], config.joint_min_deg[axis], config.joint_max_deg[axis]
                )
            if abs(target[axis] - start[axis]) < step / 2:
                print(f"Skipping {joint} {direction:+d}: too close to its limit")
                continue
            safety = checker.check_path(start[:5], target[:5], start[5], target[5])
            if not safety.safe:
                raise RuntimeError(f"unsafe {joint} trial: {safety.reason}")

            print(f"Trial {trial_index + 1}/{len(experiments)}: {joint} {direction:+d}")
            try:
                measured_start, times, states = collect_response(
                    robot, target, args.duration_s, args.sample_hz
                )
            finally:
                return_to_start(robot, start, args.duration_s * 2)
            metrics = analyze_step_response(
                times,
                states[:, axis],
                measured_start[axis],
                target[axis],
            )
            (gripper_metrics if joint == "gripper" else joint_metrics[joint]).append(metrics)
            for timestamp, state in zip(times, states, strict=True):
                row = {
                    "trial": trial_index,
                    "joint": joint,
                    "direction": direction,
                    "time_s": timestamp,
                    "target": target[axis],
                }
                row.update({name: value for name, value in zip(ALL_JOINTS, state, strict=True)})
                raw_rows.append(row)

    profile = HardwareProfile(joint_metrics, gripper_metrics, config.fps)
    if not raw_rows:
        raise RuntimeError("no response trials were completed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    profile.save(args.output)
    csv_path = args.output.with_suffix(".csv")
    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=raw_rows[0])
        writer.writeheader()
        writer.writerows(raw_rows)
    print(f"Saved {args.output} and {csv_path}")


if __name__ == "__main__":
    main()
