"""Read-only wrist-step preview; --execute opts into a bounded physical test."""

import argparse
import json
import math
from pathlib import Path
import sys
import time

from collect import HERE, JOINTS, read_key


def wrist_step(bus, home_angle, execute=False, cancelled=lambda: False,
               clock=time.perf_counter, sleep=time.sleep):
    joint = "wrist_roll"
    if not bus.is_calibrated:
        raise ValueError("Follower calibration does not match motor registers")
    if any(bus.sync_read("Torque_Enable", num_retry=2).values()):
        raise ValueError("This test requires all motors initially torque-off")
    if bus.read("Operating_Mode", joint) != 0:
        raise ValueError("Wrist motor is not in position mode")
    initial = float(bus.read("Present_Position", joint))
    if not math.isfinite(initial) or not math.isfinite(home_angle):
        raise ValueError("Invalid angle")
    target = initial + max(-3.0, min(3.0, home_angle - initial))
    cal = bus.calibration[joint]
    half_range = (cal.range_max - cal.range_min) * 180 / (bus.model_resolution_table[bus.motors[joint].model] - 1)
    if not -half_range <= target <= half_range:
        raise ValueError("Step target is outside calibrated range")
    report = {"mode": "execute" if execute else "read-only", "joint": joint,
              "initial_deg": initial, "target_deg": target, "step_deg": target - initial,
              "rate_deg_s": 1.0, "samples": []}
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2), flush=True)
    if not execute or abs(target - initial) < 1e-6:
        return report
    command = initial
    enabled = False
    try:
        raw = bus.read("Present_Position", joint, normalize=False)
        bus.write("Goal_Position", joint, raw, normalize=False)
        # Mark before the SDK call so a partial enable also receives cleanup.
        enabled = True
        bus.enable_torque(joint)
        deadline = clock() + 8
        print("Wrist-only test ACTIVE. q stops. Other joints stay torque-off.", flush=True)
        while True:
            tick = clock()
            if cancelled():
                raise RuntimeError("Wrist test cancelled")
            measured = float(bus.read("Present_Position", joint))
            if not math.isfinite(measured) or abs(measured - command) > 2:
                raise RuntimeError("Wrist tracking error exceeded 2 degrees")
            if tick > deadline:
                raise RuntimeError("Wrist test timed out")
            command += max(-0.05, min(0.05, target - command))
            bus.write("Goal_Position", joint, command)
            report["samples"].append({"monotonic_s": tick, "measured_deg": measured, "command_deg": command})
            if abs(command - target) < 1e-6 and abs(measured - target) <= 0.5:
                report["final_deg"] = measured
                return report
            sleep(max(0, 0.05 - (clock() - tick)))
    finally:
        if enabled:
            bus.disable_torque(joint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "collection_config.json")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    sys.path.insert(0, str(HERE / "lerobot" / "src"))
    from lerobot.motors import Motor, MotorCalibration, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
    from lerobot.utils.constants import HF_LEROBOT_CALIBRATION
    path = HF_LEROBOT_CALIBRATION / "robots/so_follower" / (cfg["follower_id"] + ".json")
    saved = json.loads(path.read_text())
    motors = {n: Motor(i + 1, "sts3215", MotorNormMode.DEGREES if i < 5 else MotorNormMode.RANGE_0_100)
              for i, n in enumerate(JOINTS)}
    bus = FeetechMotorsBus(cfg["follower_port"], motors,
                          {n: MotorCalibration(**saved[n]) for n in JOINTS})
    try:
        bus.connect()
        report = wrist_step(bus, cfg["start_pose"][4], args.execute, cancelled=lambda: read_key() == "q")
        output = HERE.parent / "runs" / ("wrist-motion-" + time.strftime("%Y%m%d-%H%M%S") + ".json")
        output.parent.mkdir(exist_ok=True)
        output.write_text(json.dumps(report, indent=2))
        print("Report:", output)
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
