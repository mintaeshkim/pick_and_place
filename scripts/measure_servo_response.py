"""Collect repeated single-joint steps, or reanalyze their timestamped I/O logs."""

import argparse
from pathlib import Path

from envs.so101_state.config import ControlConfig
from envs.so101_state.contracts import ARM_JOINTS
from envs.so101_state.sysid import StepConfig, analyze_session, collect_session


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port")
    parser.add_argument("--robot-id")
    parser.add_argument("--output", type=Path, help="new or empty session directory")
    parser.add_argument("--joint", choices=ARM_JOINTS, default="shoulder_pan")
    parser.add_argument("--step-deg", type=float, nargs="+", default=[1.0])
    parser.add_argument("--repeats", type=int, default=5, help="repetitions per amplitude and sign")
    parser.add_argument("--command-hz", type=int, default=25)
    parser.add_argument("--sample-hz", type=int, default=100, help="target feedback polling rate")
    parser.add_argument("--baseline-s", type=float, default=0.5)
    parser.add_argument("--duration-s", type=float, default=1.5, help="step hold duration")
    parser.add_argument("--return-s", type=float, default=2.0)
    parser.add_argument("--return-tolerance-deg", type=float, default=0.5)
    parser.add_argument(
        "--analyze", type=Path, help="reanalyze an existing session without hardware"
    )
    parser.add_argument("--no-plot", action="store_true", help="write metrics without matplotlib")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    if args.analyze:
        if args.execute:
            parser.error("--analyze cannot be combined with --execute")
        report = analyze_session(args.analyze, plot=not args.no_plot)
        print(f"Analyzed {report['completed_trials']} completed trials in {args.analyze}")
        return

    try:
        config = StepConfig(
            joint=args.joint,
            steps_deg=tuple(args.step_deg),
            repeats=args.repeats,
            command_hz=args.command_hz,
            sample_hz=args.sample_hz,
            baseline_s=args.baseline_s,
            duration_s=args.duration_s,
            return_s=args.return_s,
            return_tolerance_deg=args.return_tolerance_deg,
        )
    except ValueError as error:
        parser.error(str(error))
    count = 2 * len(config.steps_deg) * config.repeats
    print(
        f"Plan: {count} trials on {config.joint}, steps ±{config.steps_deg} deg; "
        f"commands {config.command_hz} Hz, feedback target {config.sample_hz} Hz."
    )
    if not args.execute:
        print(
            "Dry run only; no hardware connection. Add --port, --robot-id, --output and --execute."
        )
        return
    if not all((args.port, args.robot_id, args.output)):
        parser.error("--execute requires --port, --robot-id and --output")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be a new or empty directory")

    from envs.so101_state.hardware import LeRobotSO101
    from envs.so101_state.kinematics import MujocoPathChecker
    from envs.so101_state.simulation import build_model

    checker = MujocoPathChecker(build_model(), ControlConfig(fps=config.command_hz))

    def check_path(start, end):
        result = checker.check_path(start[:5], end[:5], start[5], end[5])
        if not result.safe:
            raise RuntimeError(
                f"FK preflight rejected path: {result.reason}; check pose/zero alignment"
            )

    if input("Clear the workspace and type MOVE to enable physical motion: ").strip() != "MOVE":
        raise SystemExit("Motion cancelled")
    try:
        # Keep the last bounded target on exit, including interruption; avoid dropping the arm.
        with LeRobotSO101(args.port, args.robot_id, disable_torque_on_disconnect=False) as robot:
            collect_session(robot, args.output, config, check_path, robot.metadata())
    finally:
        print(
            "Commands stopped. Torque is retained on disconnect; support the arm before power-off."
        )
    report = analyze_session(args.output, plot=not args.no_plot)
    print(f"Saved {report['completed_trials']} completed trials and analysis to {args.output}")


if __name__ == "__main__":
    main()
