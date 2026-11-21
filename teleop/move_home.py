"""Supervised follower HOME test. Default is a read-only preview, not movement."""

import argparse
import json
from pathlib import Path
import sys
import time

from collect import HERE, JOINTS, read_key
from homing import hold_current_position, home


class BusFollower:
    def __init__(self, bus):
        self.bus = bus

    def send_action(self, action):
        values = {name: float(action[name + ".pos"]) for name in JOINTS}
        self.bus.sync_write("Goal_Position", values)
        return dict(action)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "collection_config.json")
    parser.add_argument("--calibration-root", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    sys.path.insert(0, str(HERE / "lerobot" / "src"))
    from lerobot.motors import Motor, MotorCalibration, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
    from lerobot.utils.constants import HF_LEROBOT_CALIBRATION
    root = args.calibration_root or HF_LEROBOT_CALIBRATION
    path = root / "robots/so_follower" / (cfg["follower_id"] + ".json")
    calibration = json.loads(path.read_text())
    motors = {n: Motor(i + 1, "sts3215", MotorNormMode.DEGREES if i < 5 else MotorNormMode.RANGE_0_100)
              for i, n in enumerate(JOINTS)}
    bus = FeetechMotorsBus(cfg["follower_port"], motors,
                          {n: MotorCalibration(**calibration[n]) for n in JOINTS})
    enabled = False
    report = {"mode": "supervised-execute" if args.execute else "read-only", "target": cfg["start_pose"]}
    try:
        bus.connect()
        if not bus.is_calibrated:
            raise ValueError("Follower calibration does not match motor registers")
        torque = bus.sync_read("Torque_Enable", num_retry=2)
        report["initial_torque_enabled"] = torque
        measured = bus.sync_read("Present_Position", num_retry=2)
        report["initial"] = measured
        print("Training HOME test: five angles in degrees, gripper in 0-100.")
        print("Torque enabled:", json.dumps(torque))
        for name, target in zip(JOINTS, cfg["start_pose"], strict=True):
            print(f"{name}: {measured[name]:.2f} -> {target:.2f} (change {target - measured[name]:+.2f})")
        if not args.execute:
            print("Read-only preview complete. No settings changed or motion commanded.")
            return
        if any(torque.values()):
            raise ValueError(
                "Homing requires all joints initially torque-off. Stop other robot scripts, "
                "support the arm, power-cycle the follower supply, then retry."
            )
        if any(value != 0 for value in bus.sync_read("Operating_Mode", num_retry=2).values()):
            raise ValueError("All joints must already be configured for position control")
        # This is a supervised verification run, not evidence that startup homing
        # is physically verified. Only this in-memory copy enables the helper;
        # neither persistent verification nor automatic startup is changed.
        trial = dict(cfg, home_pose_verified=True, home_speed_deg_s=2.0,
                     home_gripper_speed_per_s=5.0, home_tracking_error_deg=5.0)
        print("ACTIVE: 2 deg/s arm, 5 points/s gripper. q stops the trajectory.", flush=True)
        enabled = True
        hold_current_position(bus)
        error = None
        try:
            home(BusFollower(bus), trial["start_pose"], trial, cancelled=lambda: read_key() == "q")
            report["result"] = "reached"
        except (RuntimeError, ValueError, KeyboardInterrupt) as exc:
            error = exc
            report["result"] = "stopped"
            report["error"] = str(exc) or type(exc).__name__
            # If communication is still available, hold the measured position
            # rather than continuing to push toward the last trajectory target.
            raw = bus.sync_read("Present_Position", normalize=False, num_retry=2)
            bus.sync_write("Goal_Position", raw, normalize=False)
        report["final"] = bus.sync_read("Present_Position", num_retry=2)
        output = HERE.parent / "runs" / ("home-motion-" + time.strftime("%Y%m%d-%H%M%S") + ".json")
        output.parent.mkdir(exist_ok=True)
        output.write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
        print("Report:", output)
        print("Follower is HOLDING this pose; the leader is not connected.")
        input("Support the arm, then press ENTER to release torque and exit: ")
        if error is not None:
            raise SystemExit(1)
    finally:
        if bus.is_connected:
            try:
                if enabled:
                    bus.disable_torque(num_retry=3)
            finally:
                bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
