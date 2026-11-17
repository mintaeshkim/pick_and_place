"""Home the follower, wait for manual leader alignment, then collect the same data."""

import argparse
import json
import math
from pathlib import Path
import time

from collect import HERE, JOINTS, check_pose, load_config, map_leader_action, record, vector


def wait_for_leader(robot, leader, target, cfg, cancelled=lambda: False,
                    clock=time.perf_counter, sleep=time.sleep):
    """Read-only handoff: no leader actuation or follower teleop commands."""
    print("Follower is holding HOME. Manually align the free LEADER to the printed target.", flush=True)
    print("No Enter needed. Recording starts after both match HOME for 0.5 s; q cancels.", flush=True)
    stable_since, last_report = None, -math.inf
    while True:
        tick = clock()
        if cancelled():
            raise RuntimeError("Post-home leader alignment cancelled")
        follower_pose = robot.bus.sync_read("Present_Position", num_retry=2)
        measured = [float(follower_pose[n]) for n in JOINTS]
        requested = vector(map_leader_action(leader.get_action(), cfg.get("follower_wrist_offset_deg", 0)))
        matched = all(check_pose(p, target, cfg["start_joint_tolerance_deg"],
                                 cfg["start_gripper_tolerance"]) for p in (measured, requested))
        matched = matched and check_pose(measured, requested, cfg["start_joint_tolerance_deg"],
                                        cfg["start_gripper_tolerance"])
        if matched:
            stable_since = tick if stable_since is None else stable_since
            if tick - stable_since >= 0.5:
                print("Leader aligned; beginning teleop recording.", flush=True)
                return
        else:
            stable_since = None
        if tick - last_report >= 1:
            print("HOME target:", [round(v, 1) for v in target],
                  "leader target:", [round(v, 1) for v in requested],
                  "follower:", [round(v, 1) for v in measured], flush=True)
            last_report = tick
        sleep(1 / cfg["fps"])


def make_config(args):
    cfg = load_config(args.config, hardware=args.record)
    if cfg.get("start_pose") is None:
        raise ValueError("This recorder requires a configured start_pose for homing")
    if not math.isfinite(args.home_speed_deg_s) or args.home_speed_deg_s <= 0:
        raise ValueError("Homing speed must be positive and finite")
    cfg.update(auto_home_on_start=True, home_both_on_start=False,
               home_authorized=bool(args.record), wait_for_leader_after_home=True,
               home_speed_deg_s=args.home_speed_deg_s, home_gripper_speed_per_s=10.0,
               home_tracking_error_deg=5.0)
    if args.sample:
        cfg.update(collection_mode="sample", collection_limit=1, dataset_repo_id="local/so101_sample")
        cfg["dataset_root"] = str(Path("datasets") / ("sample_homed_" + time.strftime("%Y%m%d_%H%M%S")))
    else:
        cfg["dataset_root"] = str(Path("datasets") / ("homed_" + time.strftime("%Y%m%d_%H%M%S")))
    if args.output is not None:
        cfg["dataset_root"] = str(args.output)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "collection_config.json")
    parser.add_argument("--record", action="store_true", help="Connect hardware, home follower and collect")
    parser.add_argument("--sample", action="store_true", help="One accepted sample instead of eight episodes")
    parser.add_argument("--output", type=Path, help="Fresh output folder; relative paths are under teleop")
    parser.add_argument("--home-speed-deg-s", type=float, default=5.0)
    args = parser.parse_args()
    cfg = make_config(args)
    print("Follower HOME:", dict(zip(JOINTS, cfg["start_pose"])), flush=True)
    print("Only the follower homes automatically; leader alignment is manual. Homing is excluded from saved frames.")
    if not args.record:
        print("Offline preview only; no devices connected.")
        print(json.dumps(cfg, indent=2))
        return
    record(cfg)


if __name__ == "__main__":
    main()
