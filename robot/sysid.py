"""Unloaded, one-axis-at-a-time experiments in deployment coordinates."""

import time
from dataclasses import dataclass

import numpy as np

from config import ControlConfig
from robot.control import ALL_JOINTS, HOME_POSE

COMMAND_HZ, FEEDBACK_HZ = 25, 100
HOME = np.array(HOME_POSE)
AXES = {name: i for i, name in enumerate(ALL_JOINTS)}
DEFAULT_JOINTS = ("shoulder_pan", "gripper")
HOME_TOL = np.array([3, 3, 3, 3, 3, 5])
STILL_TOL = (1, 1, 1, 1, 1, 2)
QUALITY_FRACTION = 0.4  # Annotate weak responses; not a minimum acceptable servo gain.
SIGNAL_FRACTION = (
    0.1  # Minimum progress distinguishable from a distant stall, above baseline noise.
)
EXCLUDED_NEAR = "excluded_near_target"
WEAK_RESPONSE = "recorded_weak_response"
FINISHED_TRIAL = ("passed", WEAK_RESPONSE, EXCLUDED_NEAR)
CAPTURE_SCHEMA = 4
PERIOD_NS = 1_000_000_000 // COMMAND_HZ
AUX_LATE_NS = 2_000_000
READ_RESERVE_NS = 500_000


@dataclass(frozen=True)
class Trial:
    axis: str
    delta: float
    split: str
    repeat: int

    def trajectory(self):
        """Rest → bounded move → hold → bounded return → rest; no other target changes."""
        amplitude = abs(self.delta)
        if self.axis == "gripper":
            n = int(np.ceil(amplitude / 6))  # At most six opening units per command.
        else:
            # Same gentle, bounded angular ramp for every arm joint (30 deg/s, 150 deg/s²).
            n = int(np.ceil(COMMAND_HZ * max(1.5 * amplitude / 30, np.sqrt(6 * amplitude / 150))))
        u = np.arange(1, n + 1) / n
        ramp = u if self.axis == "gripper" else u * u * (3 - 2 * u)
        for phase, fractions in (
            ("baseline", np.zeros(12)),
            ("move", ramp),
            ("hold", np.ones(20)),
            ("return", 1 - ramp),
            ("rest", np.zeros(20)),
        ):
            for fraction in fractions:
                target = HOME.copy()
                target[AXES[self.axis]] += self.delta * fraction
                yield phase, target


@dataclass(frozen=True)
class GripperSweep(Trial):
    """Three absolute steps on empty jaws; all five arm targets stay at home."""

    low: float

    @property
    def high(self):
        return HOME[-1] + self.delta

    def trajectory(self):
        for phase, opening, ticks in (
            ("baseline", HOME[-1], 12),
            ("move", self.high, 1),
            ("hold", self.high, 32),
            ("close", self.low, 1),
            ("closed", self.low, 32),
            ("return", HOME[-1], 1),
            ("rest", HOME[-1], 25),
        ):
            for _ in range(ticks):
                target = HOME.copy()
                target[-1] = opening
                yield phase, target


def gripper_sweeps():
    return [
        GripperSweep("gripper", high - HOME[-1], split, repeat, low)
        for repeat in (1, 2, 3)
        for high, low, split in ((80, 20, "validation"), (90, 10, "fit"))
    ]


def settled_opening(samples, goal):
    q = np.asarray(samples, dtype=float)[-5:]
    if q.shape != (5, len(HOME)) or not np.isfinite(q).all():
        raise ValueError("missing gripper plateau feedback")
    tail = q[:, -1]
    if np.any(abs(tail - goal) > HOME_TOL[-1]) or np.ptp(tail) > STILL_TOL[-1]:
        raise RuntimeError(f"gripper did not settle at {goal:g}; refusing the next stroke")
    return float(np.median(tail))


def amplitudes(axis):
    """Large, small, held-out. Only the units differ: arm degrees or jaw opening units."""
    return (16, 8, 12) if axis == "gripper" else (5, 2, 3.5)


def protocol(joints=DEFAULT_JOINTS, *, small_first=()):
    """Declare the split before recording. Validation amplitudes never enter the fit."""
    if not joints or any(j not in AXES for j in joints) or len(set(joints)) != len(joints):
        raise ValueError("select distinct, named SO-101 joints (or use --joints all by itself)")
    plan = []
    for axis in joints:
        first, second, unseen = amplitudes(axis)
        if axis in small_first:  # Only for reading historical captures; never used for new motion.
            first, second = second, first
        plan.extend(
            Trial(axis, sign * delta, split, repeat)
            for repeat in (1, 2)
            for split, delta in (("fit", first), ("fit", second), ("validation", unseen))
            for sign in (1, -1)
        )
    return plan


def check_start(trial, samples):
    """Five settled control reads plus the read immediately before the first move command."""
    q = np.asarray(samples, dtype=float)
    if q.shape != (6, len(HOME)) or not np.isfinite(q).all():
        raise ValueError("invalid or incomplete feedback at start")
    if np.any(np.abs(q - HOME) > HOME_TOL) or np.any(np.ptp(q, axis=0) > STILL_TOL):
        raise RuntimeError("baseline not stationary at home")
    axis = AXES[trial.axis]
    target = float(HOME[axis] + trial.delta)
    measured = float(np.median(q[:-1, axis]))
    # Never use the wider home tolerance as a reason to skip a real excursion.
    limit = min(STILL_TOL[axis], QUALITY_FRACTION * abs(trial.delta))
    return {
        "axis": trial.axis,
        "unit": units(trial.axis),
        "commanded_target": target,
        "measured_start": measured,
        "start_gap": abs(target - measured),
        "near_limit": limit,
        "baseline_span": float(np.ptp(q[:, axis])),
        "already_near": bool(np.all(np.abs(q[:, axis] - target) <= limit)),
    }


def leg_progress(start, goal, end, delta, noise):
    """Directed travel toward the actual goal and a unit-independent noise threshold."""
    gap = goal - start
    travel = float((end - start) * np.sign(gap))
    signal_floor = max(noise, SIGNAL_FRACTION * min(abs(gap), abs(delta)))
    return travel, signal_floor


def check_return(trial, start, held, tail, *, noise=0.0):
    """Safe to start again only when all axes are stationary at home. Keep small returns as data."""
    tail = np.asarray(tail, dtype=float)
    if tail.shape != (5, len(HOME)) or not (
        np.isfinite(tail).all() and np.isfinite([start, held]).all()
    ):
        raise ValueError("invalid or incomplete feedback at return")
    axis = AXES[trial.axis]
    home = float(HOME[axis])
    end = float(np.median(tail[:, axis]))
    returned, floor = leg_progress(held, home, end, trial.delta, noise)
    reference = QUALITY_FRACTION * abs(trial.delta)
    outside = np.any(np.abs(tail - HOME) > HOME_TOL, axis=0)
    moving = np.ptp(tail, axis=0) > STILL_TOL
    reasons = []
    for mask, problem in ((outside, "outside home tolerance"), (moving, "not stationary")):
        reasons.extend(f"{ALL_JOINTS[i]} {problem}" for i in np.flatnonzero(mask))
    if returned <= 0 and abs(end - home) > max(
        abs(held - home) + floor, min(STILL_TOL[axis], reference)
    ):
        reasons.append(f"{trial.axis} moved away from commanded home")
    note = ""
    if returned < reference:
        note = "weak return; settled inside home tolerance"
    elif abs(end - home) >= abs(held - home):
        note = "return overshoot; settled inside home tolerance"
    return {
        "status": "failed" if reasons else WEAK_RESPONSE if note else "passed",
        "reason": "; ".join(reasons) or note,
        "axis": trial.axis,
        "unit": units(trial.axis),
        "commanded_home": home,
        "measured_start": float(start),
        "measured_hold": float(held),
        "measured_end": end,
        "offset_from_start": end - float(start),
        "home_error": abs(end - home),
        "return_travel": returned,
        "return_quality_reference": reference,
    }


def measure_trial(
    robot, trial, number, emit, *, return_report=None, clock=time.perf_counter_ns, sleep=time.sleep
):
    """Serialize feedback and commands on one bus. Flush each I/O event via emit()."""
    period = PERIOD_NS
    axis = AXES[trial.axis]
    start = clock()
    last_send = start - period
    last_read_ns = 0
    last_target = HOME
    initial = held = None
    report = {} if return_report is None else return_report
    report["aux_reads_skipped"] = 0
    baseline, hold, closed, rest = [], [], [], []
    limits = ControlConfig()
    low = np.r_[limits.joint_min_deg, limits.gripper_min]
    high = np.r_[limits.joint_max_deg, limits.gripper_max]
    lo, hi = sorted((HOME[axis], HOME[axis] + trial.delta))
    wide = isinstance(trial, GripperSweep)
    if wide:
        lo, hi = trial.low, trial.high

    def wait_until(ns):
        remaining = ns - clock()
        if remaining > 0:
            sleep(remaining / 1e9)

    def io(kind, due, target=None, *, aux_deadline=None):
        nonlocal last_read_ns
        t0 = clock()
        if aux_deadline is not None and (
            t0 > due + AUX_LATE_NS or t0 + last_read_ns + READ_RESERVE_NS > aux_deadline
        ):
            # Judge the actual wake-up, not the time before sleeping. Never drop a primary read.
            report["aux_reads_skipped"] += 1
            return
        row = {"trial": number, "phase": phase, "kind": kind, "due_ns": due, "start_ns": t0}
        if target is not None:
            if not np.all((low <= target) & (target <= high)):
                raise ValueError("refusing an out-of-bounds target")
            row["requested"] = target.tolist()
        try:
            value = np.asarray(robot.read() if kind == "read" else robot.send(target), float)
            end = clock()
            if value.shape != (6,) or not np.isfinite(value).all():
                raise ValueError("invalid six-axis driver response")
        except BaseException as exc:
            emit(dict(row, end_ns=clock(), error=str(exc)))
            raise
        row["measured" if kind == "read" else "sent"] = value.tolist()
        emit(dict(row, end_ns=end))
        if end - t0 >= period:
            raise RuntimeError(f"{kind} exceeded one control period; stopping")
        if kind == "write" and not np.allclose(value, target, rtol=0, atol=0.5):
            raise RuntimeError("driver changed the requested target")
        if kind == "read":
            last_read_ns = end - t0
            if not np.all((low <= value) & (value <= high)):
                raise RuntimeError("feedback outside deployment limits; stopping")
            if not lo - HOME_TOL[axis] <= value[axis] <= hi + HOME_TOL[axis]:
                raise RuntimeError("measured axis outside the trial's travel envelope; stopping")
            # Inactive axes stay near home; allow the active servo time to follow the ramp.
            tol = HOME_TOL.copy()
            tol[axis] = (hi - lo if wide else amplitudes(trial.axis)[0]) + HOME_TOL[axis]
            if np.any(np.abs(value - last_target) > tol):
                raise RuntimeError("tracking error or inactive-axis drift; stopping")
        return value, t0

    for tick, (phase, target) in enumerate(trial.trajectory()):
        due = start + tick * period
        wait_until(due)
        pose, _ = io("read", due)
        if phase == "baseline":
            baseline.append(pose)
        elif phase == "hold":
            hold.append(pose)
        elif phase == "closed":
            closed.append(pose)
        elif phase == "rest":
            rest.append(pose)
        elif phase == "move" and initial is None:
            report.update(check_start(trial, [*baseline[-5:], pose]))
            initial = report["measured_start"]
            if report["already_near"]:
                # Only HOME has been sent. Leave it in effect; never issue this excursion.
                if clock() >= due + period:
                    raise RuntimeError("command deadline missed before start check")
                report.update(status=EXCLUDED_NEAR, reason="settled start already near target")
                wait_until(last_send + period)
                return
        if wide:
            # A large step can have a large instantaneous target error. Require directed
            # movement within 0.4 s and a settled endpoint before reversing direction.
            origin = None
            if phase == "hold" and len(hold) == 10:
                origin = initial
            elif phase == "closed" and len(closed) == 10:
                origin = report["measured_high"]
            elif phase == "rest" and len(rest) == 10:
                origin = held
            if origin is not None:
                gap = target[-1] - origin
                if (pose[-1] - origin) * np.sign(gap) <= SIGNAL_FRACTION * abs(gap):
                    raise RuntimeError(
                        f"gripper stalled or moved the wrong way in {phase}; stopping"
                    )
            if phase == "close":
                report["measured_high"] = settled_opening([*hold, pose], hi)
            if phase == "return":
                held = report["measured_low"] = settled_opening([*closed, pose], lo)
        if phase == "return" and held is None:
            held = float(np.median(hold[-5:], axis=0)[axis])
            goal = report["commanded_target"]
            travel, floor = leg_progress(initial, goal, held, trial.delta, report["baseline_span"])
            reference = abs(trial.delta) * QUALITY_FRACTION
            report.update(
                outbound_travel=travel,
                outbound_signal_floor=floor,
                outbound_quality_reference=reference,
            )
            if abs(held - goal) > report["near_limit"] and travel <= floor:
                reason = f"{trial.axis} did not follow the excursion"
                report.update(status="failed", reason=reason, measured_hold=held)
                raise RuntimeError(
                    f"{reason}: start {initial:.2f}, target {goal:g}, hold {held:.2f}; "
                    f"signed travel {travel:.2f} <= signal floor {floor:.2f} {units(trial.axis)}; stopping"
                )
        # Never catch up by sending a burst. If a full deadline is lost, stop.
        wait_until(last_send + 3 * period // 4)
        if clock() >= due + period:
            raise RuntimeError("command deadline missed before sending")
        last_target, last_send = io("write", due, target)
        if clock() >= due + period:
            raise RuntimeError("command deadline missed during send")
        for sample in range(1, FEEDBACK_HZ // COMMAND_HZ):
            poll = due + sample * period // (FEEDBACK_HZ // COMMAND_HZ)
            if poll + last_read_ns + READ_RESERVE_NS > due + period:
                report["aux_reads_skipped"] += 1
                continue  # Even an on-time read would leave too little room for the primary tick.
            wait_until(poll)
            io("read", poll, aux_deadline=due + period)
    final_due = last_send + period
    wait_until(final_due)  # No inter-trial burst; always capture feedback after the last command.
    final, _ = io("read", final_due)
    tail = np.asarray([*rest[-4:], final])
    return_leg = Trial("gripper", lo - HOME[-1], trial.split, trial.repeat) if wide else trial
    result = check_return(return_leg, initial, held, tail, noise=report["baseline_span"])
    report.update(result)
    if result["status"] == "failed":
        raise RuntimeError(
            f"{result['reason']}; {trial.axis} start {initial:.2f}, hold {held:.2f}, "
            f"end {result['measured_end']:.2f}, commanded home {result['commanded_home']:g}; "
            f"signed return {result['return_travel']:.2f} {result['unit']}"
        )
    if not wide and report["outbound_travel"] < report["outbound_quality_reference"]:
        report.update(
            status=WEAK_RESPONSE,
            reason="; ".join(filter(None, ("weak outbound", result["reason"]))),
        )


def units(axis):
    return "opening units (0–100)" if axis == "gripper" else "degrees"
