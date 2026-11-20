"""Optional rate-limited startup homing; no collision planner or angle remapping."""

import math
import time

NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def validate_home_target(bus, target):
    if len(target) != 6 or not all(math.isfinite(v) for v in target):
        raise ValueError("Homing target requires six finite values")
    if not bus.is_calibrated:
        raise ValueError("Hardware calibration no longer matches the selected calibration file")
    for i, name in enumerate(NAMES):
        if i < 5:
            cal = bus.calibration[name]
            model = bus.motors[name].model
            half_range = (cal.range_max - cal.range_min) * 180 / (bus.model_resolution_table[model] - 1)
            low, high = -half_range, half_range
        else:
            low, high = 0, 100
        if not low <= target[i] <= high:
            raise ValueError(f"{name} homing target outside calibrated limits [{low}, {high}]")


def hold_current_position(bus):
    """Set the measured raw position as the target BEFORE enabling torque."""
    raw = bus.sync_read("Present_Position", normalize=False, num_retry=2)
    bus.sync_write("Goal_Position", raw, normalize=False)
    # These idempotent writes can lose an acknowledgement on the serial bus.
    # Retry twice; persistent failures still abort through the caller's cleanup.
    bus.enable_torque(num_retry=2)


def home(robot, target, cfg, cancelled=lambda: False, clock=time.perf_counter, sleep=time.sleep):
    if not (cfg.get("home_pose_verified", False) or cfg.get("home_authorized", False)):
        raise ValueError("Verify physical correspondence and clearance before enabling homing")
    validate_home_target(robot.bus, target)
    period = 1 / cfg["fps"]
    speed = cfg["home_speed_deg_s"]
    gripper_speed = cfg["home_gripper_speed_per_s"]
    for value in (speed, gripper_speed, cfg["home_tracking_error_deg"]):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Homing speed and tracking limits must be positive")
    measured = robot.bus.sync_read("Present_Position", num_retry=2)
    command = [float(measured[n]) for n in NAMES]
    duration = max(abs(t - q) / (speed if i < 5 else gripper_speed)
                   for i, (t, q) in enumerate(zip(target, command, strict=True)))
    deadline = clock() + duration + 10
    while True:
        start = clock()
        if cancelled():
            raise RuntimeError("Startup homing cancelled; last target remains held")
        measured = robot.bus.sync_read("Present_Position", num_retry=2)
        q = [float(measured[n]) for n in NAMES]
        if not all(math.isfinite(v) for v in q):
            raise RuntimeError("Invalid joint read during homing")
        if any(abs(q[i] - command[i]) > cfg["home_tracking_error_deg"] for i in range(5)):
            details = {n: {"measured": round(q[i], 2), "command": round(command[i], 2),
                           "target": target[i]} for i, n in enumerate(NAMES)}
            raise RuntimeError(f"Homing tracking error exceeded limit; last target remains held. Joints: {details}")
        if start > deadline:
            details = {n: {"measured": round(q[i], 2), "command": round(command[i], 2),
                           "target": target[i]} for i, n in enumerate(NAMES)}
            raise RuntimeError(f"Homing timed out; last target remains held. Joints: {details}")
        # Fixed per-tick limit prevents delayed iterations from creating larger jumps.
        next_command = [c + max(-rate * period, min(rate * period, t - c))
                        for c, t, rate in zip(command, target, [speed]*5 + [gripper_speed], strict=True)]
        sent = robot.send_action({f"{n}.pos": v for n, v in zip(NAMES, next_command, strict=True)})
        command = [float(sent[f"{n}.pos"]) for n in NAMES]
        if all(abs(c - t) < 1e-6 for c, t in zip(command, target, strict=True)) and all(
                abs(q[i] - target[i]) <= (2 if i < 5 else 5) for i in range(6)):
            return
        sleep(max(0, period - (clock() - start)))


class BusActuator:
    """Position-command adapter used only while the leader is actively homing."""

    def __init__(self, bus):
        self.bus = bus

    def send_action(self, action):
        self.bus.sync_write("Goal_Position", {n: float(action[n + ".pos"]) for n in NAMES})
        return dict(action)


def home_pair(follower, leader, cfg, cancelled=lambda: False,
              clock=time.perf_counter, sleep=time.sleep):
    if not cfg.get("home_both_on_start", False):
        raise ValueError("Dual homing requires explicit --home-both")
    target = cfg["start_pose"]
    for arm in (follower, leader):
        validate_home_target(arm.bus, target)
        if any(v != 0 for v in arm.bus.sync_read("Operating_Mode", num_retry=2).values()):
            raise ValueError("Both arms must be in position mode")
    speed = cfg.get("home_speed_deg_s", 10.0)
    gripper_speed = cfg.get("home_gripper_speed_per_s", 20.0)
    fps = cfg["fps"]
    if any(not math.isfinite(v) or v <= 0 for v in (speed, gripper_speed, fps)):
        raise ValueError("Dual homing speeds and FPS must be positive and finite")
    pause_error = cfg.get("home_pause_error_deg", 4.0)
    resume_error = cfg.get("home_resume_error_deg", 3.0)
    catchup_timeout = cfg.get("home_catchup_timeout_s", 30.0)
    if not (math.isfinite(pause_error) and math.isfinite(resume_error) and
            math.isfinite(catchup_timeout) and 0 < resume_error < pause_error < 5 and catchup_timeout > 0):
        raise ValueError("Require 0 < resume error < pause error < 5 degrees and finite catch-up timeout")
    period = 1 / fps
    report = {"target": list(target), "arm_speed_deg_s": speed,
              "gripper_speed_per_s": gripper_speed, "concurrent": True, "initial": {},
              "catchup_pauses": 0}
    arms = {"follower": follower, "leader": leader}
    commands = {}
    for name, arm in (("follower", follower), ("leader", leader)):
        if cancelled():
            raise RuntimeError("Dual homing cancelled")
        report["initial"][name] = arm.bus.sync_read("Present_Position", num_retry=2)
        hold_current_position(arm.bus)
        held = arm.bus.sync_read("Present_Position", num_retry=2)
        commands[name] = [float(held[n]) for n in NAMES]
    rates = [speed]*5 + [gripper_speed]
    duration = max(abs(t - q) / rate for command in commands.values()
                   for t, q, rate in zip(target, command, rates, strict=True))
    motion_deadline = clock() + max(120.0, 2 * duration + catchup_timeout)
    paused_since = None
    print(f"Homing BOTH arms together at up to {speed:g} deg/s; keep hands clear. q stops.", flush=True)
    while True:
        tick = clock()
        if cancelled():
            raise RuntimeError("Dual homing cancelled")
        positions = {name: arm.bus.sync_read("Present_Position", num_retry=2) for name, arm in arms.items()}
        # Check both arms before issuing either arm's next movement command.
        for name, measured in positions.items():
            if not all(math.isfinite(measured[n]) for n in NAMES):
                raise RuntimeError(f"Invalid {name} position during dual homing")
            if any(abs(measured[n] - commands[name][i]) > 5 for i, n in enumerate(NAMES[:5])):
                details = {n: {"measured": round(measured[n], 2), "command": round(commands[name][i], 2),
                               "target": target[i]} for i, n in enumerate(NAMES)}
                raise RuntimeError(f"{name} dual-homing tracking error exceeded 5 degrees. Joints: {details}")
        if tick > motion_deadline:
            raise RuntimeError(f"Dual homing timed out. Measured: {positions}; commands: {commands}; target: {target}")
        errors = [(abs(positions[name][n] - commands[name][i]), name, n)
                  for name in arms for i, n in enumerate(NAMES[:5])]
        worst_error, worst_arm, worst_joint = max(errors)
        if paused_since is None and worst_error >= pause_error:
            paused_since = tick
            report["catchup_pauses"] += 1
            print(f"Holding both targets for catch-up: {worst_arm}.{worst_joint}, lag {worst_error:.2f} deg", flush=True)
        elif paused_since is not None:
            if worst_error <= resume_error:
                paused_since = None
                print("Tracking recovered; continuing homing.", flush=True)
            elif tick - paused_since >= catchup_timeout:
                raise RuntimeError(f"{worst_arm}.{worst_joint} did not catch up within {catchup_timeout:g}s; "
                                   f"lag {worst_error:.2f} deg. Measured: {positions}; commands: {commands}")
        for name, arm in arms.items():
            command = (list(commands[name]) if paused_since is not None else
                       [c + max(-rate * period, min(rate * period, t - c))
                        for c, t, rate in zip(commands[name], target, rates, strict=True)])
            sent = BusActuator(arm.bus).send_action({n + ".pos": v for n, v in zip(NAMES, command, strict=True)})
            commands[name] = [float(sent[n + ".pos"]) for n in NAMES]
        if all(abs(c - t) < 1e-6 for command in commands.values() for c, t in zip(command, target, strict=True)) and all(
                abs(p[n] - target[i]) <= (cfg["start_joint_tolerance_deg"] if i < 5 else
                                         cfg["start_gripper_tolerance"])
                for p in positions.values() for i, n in enumerate(NAMES)):
            break
        sleep(max(0, period - (clock() - tick)))
    deadline = clock() + 5
    while True:
        if cancelled():
            raise RuntimeError("Dual homing cancelled")
        positions = {name: arm.bus.sync_read("Present_Position", num_retry=2)
                     for name, arm in (("follower", follower), ("leader", leader))}
        matched = all(
            abs(positions["follower"][n] - positions["leader"][n]) <=
            (cfg["start_joint_tolerance_deg"] if i < 5 else cfg["start_gripper_tolerance"])
            for i, n in enumerate(NAMES))
        at_home = all(abs(p[n] - target[i]) <=
                      (cfg["start_joint_tolerance_deg"] if i < 5 else cfg["start_gripper_tolerance"])
                      for p in positions.values() for i, n in enumerate(NAMES))
        if matched and at_home:
            report["final"] = positions
            return report
        if clock() >= deadline:
            raise RuntimeError("Arms did not settle at matching HOME targets; recording not started")
        sleep(0.05)


def release_leader_for_recording(leader, cancelled=lambda: False, sleep=time.sleep):
    print("Both arms homed. Take hold of the LEADER; recording begins in 3 seconds.", flush=True)
    for remaining in (3, 2, 1):
        print(remaining, flush=True)
        for _ in range(10):
            if cancelled():
                raise RuntimeError("Recording countdown cancelled")
            sleep(0.1)
    leader.bus.disable_torque()
    print("RECORDING: leader is free to move; follower tracks it.", flush=True)
