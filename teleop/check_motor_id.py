"""Read the ID of one physically isolated follower motor without changing registers."""

import argparse
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
EXPECTED = {"shoulder_pan": 1, "shoulder_lift": 2, "elbow_flex": 3,
            "wrist_flex": 4, "wrist_roll": 5, "gripper": 6}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint", choices=EXPECTED, required=True, help="Physical motor connected alone")
    parser.add_argument("--port", default="COM10")
    parser.add_argument("--isolated", action="store_true", help="Only this physical motor is connected")
    args = parser.parse_args()
    if not args.isolated:
        parser.error("Power off and connect only the selected physical motor, then pass --isolated")
    sys.path.insert(0, str(HERE / "lerobot" / "src"))
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus

    class ReadOnlyBus(FeetechMotorsBus):
        def _write(self, *a, **kw):
            raise RuntimeError("Motor-register writes forbidden during ID check")

        def sync_write(self, *a, **kw):
            raise RuntimeError("Motor-register writes forbidden during ID check")

    bus = ReadOnlyBus(args.port, {args.joint: Motor(EXPECTED[args.joint], "sts3215", MotorNormMode.DEGREES)})
    report = {"physical_joint": args.joint, "expected_id": EXPECTED[args.joint],
              "port": args.port, "baudrate": 1000000, "mode": "read-only"}
    try:
        bus.connect(handshake=False)
        bus.set_baudrate(1000000)
        found = bus.broadcast_ping() or {}
        report["found_ids_and_models"] = found
        report["matches"] = len(found) == 1 and EXPECTED[args.joint] in found and \
            found[EXPECTED[args.joint]] == bus.model_number_table["sts3215"]
        output = HERE.parent / "runs" / ("motor-id-" + args.joint + "-" + time.strftime("%Y%m%d_%H%M%S") + ".json")
        output.parent.mkdir(exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        print("No registers changed, no movement commanded. Report:", output)
        if not report["matches"]:
            raise SystemExit(1)
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
