"""Normal leader -> follower teleop, without cameras, recording or HOME gates."""

import argparse
import math
from pathlib import Path
import sys
import time

from collect import HERE, configure_follower_hold, load_config, map_leader_action, read_key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "collection_config.json")
    parser.add_argument("--wrist-offset-deg", type=float, help="Override follower wrist alignment correction")
    parser.add_argument("--fps", type=float, help="Target control-loop frequency")
    args = parser.parse_args()
    cfg = load_config(args.config, hardware=True)
    offset = cfg.get("follower_wrist_offset_deg", 0) if args.wrist_offset_deg is None else args.wrist_offset_deg
    fps = cfg.get("teleop_fps", 60) if args.fps is None else args.fps
    if not math.isfinite(offset) or not math.isfinite(fps) or fps <= 0:
        parser.error("Offset must be finite and FPS positive and finite")
    sys.path.insert(0, str(HERE / "lerobot" / "src"))
    from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
    from lerobot.robots.so_follower.so_follower import SO101Follower
    from lerobot.teleoperators.so_leader.config_so_leader import SO101LeaderConfig
    from lerobot.teleoperators.so_leader.so_leader import SO101Leader

    class HoldingFollower(SO101Follower):
        def configure(self):
            configure_follower_hold(self)

    robot = HoldingFollower(SO101FollowerConfig(port=cfg["follower_port"], id=cfg["follower_id"],
        use_degrees=True, cameras={}, max_relative_target=None, perturb_enabled=False))
    leader = SO101Leader(SO101LeaderConfig(port=cfg["leader_port"], id=cfg["leader_id"], use_degrees=True))
    if not robot.calibration or not leader.calibration:
        raise ValueError("Existing calibration files are required")
    print(f"Normal teleop: target {fps:g} Hz; follower wrist = leader wrist {offset:+g} degrees.", flush=True)
    print("Follower moves to leader on connection. Keep path clear. q/Ctrl+C stops and releases torque.", flush=True)
    try:
        leader.connect(calibrate=False)
        if not leader.is_calibrated:
            raise ValueError("Leader calibration does not match hardware")
        robot.connect(calibrate=False)
        if not robot.is_calibrated:
            raise ValueError("Follower calibration does not match hardware")
        frames = 0
        last_report = time.perf_counter()
        while True:
            tick = time.perf_counter()
            if read_key() == "q":
                break
            # Same position-command path as LeRobot teleop, without observation,
            # camera, dataset, relative-target clipping, or homing work in this loop.
            requested = map_leader_action(leader.get_action(), offset)
            robot.send_action(requested)
            frames += 1
            now = time.perf_counter()
            if now - last_report >= 2:
                print(f"Actual control rate: {frames / (now - last_report):.1f} Hz", flush=True)
                frames, last_report = 0, now
            time.sleep(max(0, 1 / fps - (time.perf_counter() - tick)))
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if robot.bus.is_connected:
                robot.disconnect()
        finally:
            if leader.is_connected:
                leader.disconnect()


if __name__ == "__main__":
    main()
