"""Run a frozen RGB policy at 25 Hz; --execute enables joint target transmission."""

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path

import torch

from envs.so101_state.hardware import LeRobotSO101
from envs.so101_vision.cameras import RGBCamera
from envs.so101_vision.deployment import run_episode
from envs.so101_vision.observation import CAMERAS
from envs.so101_vision.policy import VisionJointPolicy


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


if __name__ == "__main__":
    main()
