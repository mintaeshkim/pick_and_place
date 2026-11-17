"""Configure one isolated follower servo's ID/baudrate; defaults to wrist roll."""

import argparse
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
MOTOR_IDS = {"shoulder_pan": 1, "shoulder_lift": 2, "elbow_flex": 3,
             "wrist_flex": 4, "wrist_roll": 5, "gripper": 6}


def configure(bus, motor="wrist_roll"):
    """Use LeRobot's single-servo setup; never command position or enable torque."""
    # Refuse an obviously connected chain before any register writes. Physical
    # isolation is still required: duplicate IDs can be hidden by a bus collision.
    bus.set_baudrate(bus.default_baudrate)
    found = bus.broadcast_ping() or {}
    if len(found) > 1:
        raise RuntimeError(f"Multiple motor IDs detected {sorted(found)}. Isolate the selected motor; nothing was configured.")
    expected_id = MOTOR_IDS[motor]
    bus.setup_motor(motor)
    actual_id = bus.read("ID", motor, normalize=False, num_retry=2)
    torque = bus.read("Torque_Enable", motor, normalize=False, num_retry=2)
    if actual_id != expected_id or torque != 0:
        raise RuntimeError(f"Verification failed: ID={actual_id}, Torque_Enable={torque}")
    return {"id": actual_id, "baudrate": bus.default_baudrate, "torque_enabled": torque}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "collection_config.json")
    parser.add_argument("--port", help="Override follower COM port")
    parser.add_argument("--joint", choices=MOTOR_IDS, default="wrist_roll", help="Physical joint connected alone")
    parser.add_argument("--execute", action="store_true", help="Write ID/baudrate to the isolated motor")
    parser.add_argument("--isolated", action="store_true", help="Confirm ONLY selected servo is wired to controller")
    args = parser.parse_args()
    if args.execute and not args.isolated:
        parser.error("Power off, isolate the selected servo, reconnect power, then pass --isolated")
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    port = args.port or cfg["follower_port"]
    expected_id = MOTOR_IDS[args.joint]
    print(f"Isolated {args.joint} setup: port {port}, target ID {expected_id}, baudrate 1000000.", flush=True)
    if not args.execute:
        print("Preview only: no ports opened. Execution requires --execute --isolated.")
        return
    sys.path.insert(0, str(HERE / "lerobot" / "src"))
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
    mode = MotorNormMode.RANGE_0_100 if args.joint == "gripper" else MotorNormMode.DEGREES
    bus = FeetechMotorsBus(port, {args.joint: Motor(expected_id, "sts3215", mode)})
    try:
        bus.connect(handshake=False)
        report = configure(bus, args.joint)
        report.update(port=port, host_unix_ns=time.time_ns(), motor=args.joint)
        output = HERE.parent / "runs" / ("motor-config-" + args.joint + "-" + time.strftime("%Y%m%d_%H%M%S") + ".json")
        output.parent.mkdir(exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("Verified:", json.dumps(report), flush=True)
        print("Report:", output)
        print("Power OFF before restoring the full motor chain. Recalibrate follower before motion.")
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
