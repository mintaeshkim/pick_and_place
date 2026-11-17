"""Align follower wrist-roll calibration to an already physically aligned leader."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
import time

from collect import HERE, JOINTS


def calculate_offset(old_offset, follower_raw, leader_raw):
    # Feetech: Present_Position = Actual_Position - Homing_Offset.
    # Both wrist ranges are 0..4095, so matching raw positions matches degrees.
    delta = follower_raw - leader_raw
    if abs(delta) * 360 / 4095 > 30:
        raise ValueError("Difference exceeds 30 degrees; verify physical alignment before correcting")
    result = old_offset + delta
    if not -2047 <= result <= 2047:
        raise ValueError("New homing offset exceeds the servo register range; do not apply")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "collection_config.json")
    parser.add_argument("--apply", action="store_true", help="Write only the follower wrist homing offset and save its calibration")
    parser.add_argument("--aligned", action="store_true", help="Confirm grippers are physically aligned and will be held still")
    args = parser.parse_args()
    if args.apply and not args.aligned:
        parser.error("Physically align both wrists with torque off, then use --apply --aligned")
    cfg = json.loads(args.config.read_text())
    if cfg.get("follower_wrist_offset_deg", 0) != 0:
        raise ValueError("Set the software wrist offset to 0 before correcting calibration")
    sys.path.insert(0, str(HERE / "lerobot" / "src"))
    from lerobot.motors import Motor, MotorCalibration, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
    from lerobot.utils.constants import HF_LEROBOT_CALIBRATION

    class RestrictedBus(FeetechMotorsBus):
        allow_write = False

        def write(self, register, motor, value, **kwargs):
            if not self.allow_write or motor != "wrist_roll" or register not in ("Homing_Offset", "Lock"):
                raise RuntimeError("Only follower wrist homing-offset/lock writes are allowed")
            return super().write(register, motor, value, **kwargs)

        def sync_write(self, *a, **kw):
            raise RuntimeError("Movement/torque commands forbidden during calibration alignment")

    buses, saved, paths = {}, {}, {}
    try:
        for role, directory in (("follower", "robots/so_follower"), ("leader", "teleoperators/so_leader")):
            path = HF_LEROBOT_CALIBRATION / directory / (cfg[role + "_id"] + ".json")
            saved[role] = json.loads(path.read_text())
            paths[role] = path
            motors = {n: Motor(i + 1, "sts3215", MotorNormMode.DEGREES if i < 5 else MotorNormMode.RANGE_0_100)
                      for i, n in enumerate(JOINTS)}
            bus = RestrictedBus(cfg[role + "_port"], motors,
                {n: MotorCalibration(**saved[role][n]) for n in JOINTS})
            buses[role] = bus
            bus.connect()
            if not bus.is_calibrated:
                raise ValueError(f"{role} calibration file does not match motor registers")
            if not bus.is_calibrated:
                raise ValueError(f"{role} calibration file differs from motor registers")
            if any(bus.sync_read("Torque_Enable", num_retry=2).values()):
                raise ValueError(f"Stop teleop first: all {role} joints must be torque-off")
            wrist = saved[role]["wrist_roll"]
            if (wrist["range_min"], wrist["range_max"]) != (0, 4095):
                raise ValueError("This correction requires standard 0..4095 wrist ranges")
        follower, leader = buses["follower"], buses["leader"]
        raw = {role: bus.read("Present_Position", "wrist_roll", normalize=False, num_retry=2)
               for role, bus in buses.items()}
        old = saved["follower"]["wrist_roll"]["homing_offset"]
        new = calculate_offset(old, raw["follower"], raw["leader"])
        report = {"raw_positions": raw, "difference_deg": (raw["follower"]-raw["leader"])*360/4095,
                  "old_follower_homing_offset": old, "new_follower_homing_offset": new,
                  "mode": "apply" if args.apply else "read-only-preview"}
        print(json.dumps(report, indent=2), flush=True)
        if not args.apply:
            print("Preview only. No calibration or motor registers changed.")
            return
        # Reject movement or an externally edited file between preview and write.
        for role, bus in buses.items():
            current = bus.read("Present_Position", "wrist_roll", normalize=False, num_retry=2)
            if abs(current - raw[role]) > 3:
                raise RuntimeError("A wrist moved during measurement; hold both still and retry")
        if json.loads(paths["follower"].read_text()) != saved["follower"]:
            raise RuntimeError("Follower calibration file changed during measurement")
        stamp = time.strftime("%Y%m%d_%H%M%S") + "_" + str(time.time_ns())
        backup_dir = HERE / "calibration_backups"
        backup_dir.mkdir(exist_ok=True)
        backup = backup_dir / ("follower_before_wrist_alignment_" + stamp + ".json")
        shutil.copy2(paths["follower"], backup)
        updated = json.loads(json.dumps(saved["follower"]))
        updated["wrist_roll"]["homing_offset"] = new
        old_lock = follower.read("Lock", "wrist_roll", normalize=False, num_retry=2)
        follower.allow_write = True
        temp_path = paths["follower"].with_name(paths["follower"].name + "." + stamp + ".tmp")
        try:
            follower.write("Lock", "wrist_roll", 0)
            follower.write("Homing_Offset", "wrist_roll", new)
            actual = {n: asdict(v) for n, v in follower.read_calibration().items()}
            if actual != updated:
                raise RuntimeError("Calibration readback differs from the planned wrist-only change")
            final_raw = follower.read("Present_Position", "wrist_roll", normalize=False, num_retry=2)
            leader_raw = leader.read("Present_Position", "wrist_roll", normalize=False, num_retry=2)
            if abs(final_raw - leader_raw) * 360 / 4095 > 1:
                raise RuntimeError("Wrists did not align within 1 degree; restoring previous offset")
            follower.write("Lock", "wrist_roll", old_lock)
            temp_path.write_text(json.dumps(updated, indent=4), encoding="utf-8")
            temp_path.replace(paths["follower"])
        except BaseException:
            follower.write("Lock", "wrist_roll", 0)
            follower.write("Homing_Offset", "wrist_roll", old)
            follower.write("Lock", "wrist_roll", old_lock)
            raise
        finally:
            follower.allow_write = False
            if temp_path.exists():
                temp_path.unlink()
        print("Follower wrist calibration updated and verified. No motion was commanded.")
        print("Backup:", backup)
        print("Leader calibration and other joints were unchanged. Keep software wrist offset at 0.")
    finally:
        for bus in buses.values():
            if bus.is_connected:
                bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
