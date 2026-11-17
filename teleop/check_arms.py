"""Read joint positions and calibration registers without changing motor settings."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

from collect import HERE, JOINTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "collection_config.json")
    parser.add_argument("--calibration-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--motor-status", action="store_true", help="Also read gains, torque limits and voltage")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    sys.path.insert(0, str(HERE / "lerobot" / "src"))
    from lerobot.motors import Motor, MotorCalibration, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus

    class ReadOnlyBus(FeetechMotorsBus):
        def write(self, *args, **kwargs):
            raise RuntimeError("Motor-register writes are forbidden in this diagnostic")

        def sync_write(self, *args, **kwargs):
            raise RuntimeError("Motor-register writes are forbidden in this diagnostic")

    report = {"host_unix_ns": time.time_ns(), "mode": "read-only", "arms": {}}
    for role, directory in (("follower", "robots/so_follower"), ("leader", "teleoperators/so_leader")):
        calibration_path = args.calibration_root / directory / (cfg[f"{role}_id"] + ".json")
        saved = json.loads(calibration_path.read_text(encoding="utf-8"))
        calibration = {name: MotorCalibration(**saved[name]) for name in JOINTS}
        motors = {name: Motor(index + 1, "sts3215", MotorNormMode.DEGREES if index < 5
                             else MotorNormMode.RANGE_0_100) for index, name in enumerate(JOINTS)}
        bus = ReadOnlyBus(port=cfg[f"{role}_port"], motors=motors, calibration=calibration)
        row = {"port": cfg[f"{role}_port"], "calibration_file": str(calibration_path)}
        try:
            bus.connect()
            hardware = {name: asdict(value) for name, value in bus.read_calibration().items()}
            differences = {name: {field: {"saved": saved[name][field], "hardware": hardware[name][field]}
                for field in ("homing_offset", "range_min", "range_max")
                if saved[name][field] != hardware[name][field]} for name in JOINTS}
            row.update(
                calibration_matches=bus.is_calibrated,
                calibration_differences={name: values for name, values in differences.items() if values},
                positions=bus.sync_read("Present_Position", num_retry=2),
                raw_positions=bus.sync_read("Present_Position", normalize=False, num_retry=2),
                torque_enabled=bus.sync_read("Torque_Enable", num_retry=2),
                hardware_calibration=hardware,
            )
            if args.motor_status:
                row["motor_status_raw"] = {register: bus.sync_read(register, normalize=False, num_retry=2)
                    for register in ("P_Coefficient", "I_Coefficient", "D_Coefficient", "Max_Torque_Limit",
                                     "Torque_Limit", "Protection_Current", "Overload_Torque", "Present_Voltage")}
        except Exception as error:
            row["error"] = str(error)
        finally:
            if bus.is_connected:
                bus.disconnect(disable_torque=False)
        report["arms"][role] = row
        print(role + ": " + json.dumps(row, indent=2), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved", args.output)
    if any("error" in row or not row.get("calibration_matches") for row in report["arms"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
