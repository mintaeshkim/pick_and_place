"""Repeated position steps with serialized I/O, host timestamps, and offline analysis."""

import csv
import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from envs.so101_state.config import ControlConfig
from envs.so101_state.contracts import ARM_JOINTS

JOINTS = (*ARM_JOINTS, "gripper")
EVENT_FIELDS = [
    "event",
    "trial",
    "joint",
    "phase",
    "kind",
    "scheduled_ns",
    "start_ns",
    "end_ns",
    "lateness_ns",
    "skipped_slots",
    "command_event",
    "error",
    *[f"{prefix}_{joint}" for prefix in ("requested", "sent", "measured") for joint in JOINTS],
]


@dataclass(frozen=True, slots=True)
class StepConfig:
    joint: str = "shoulder_pan"
    steps_deg: tuple[float, ...] = (1.0,)
    repeats: int = 5
    command_hz: int = 25
    sample_hz: int = 100
    baseline_s: float = 0.5
    duration_s: float = 1.5
    return_s: float = 2.0
    return_tolerance_deg: float = 0.5

    def __post_init__(self):
        counts = (self.repeats, self.command_hz, self.sample_hz)
        if self.joint not in ARM_JOINTS or not all(isinstance(x, int) and x > 0 for x in counts):
            raise ValueError("select one arm joint, positive repeats, and a positive command rate")
        if self.sample_hz < self.command_hz:
            raise ValueError("feedback target rate must be at least the command rate")
        values = (
            *self.steps_deg,
            self.baseline_s,
            self.duration_s,
            self.return_s,
            self.return_tolerance_deg,
        )
        if not self.steps_deg or not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError(
                "step sizes, phase durations, and tolerances must be finite and positive"
            )
        maximum = np.rad2deg(ControlConfig().max_joint_delta_rad[ARM_JOINTS.index(self.joint)])
        if max(self.steps_deg) > maximum:
            raise ValueError(f"step exceeds the current policy's {maximum:.2f} degree offset bound")


def _vector(value):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (6,) or not np.isfinite(value).all():
        raise ValueError("feedback/command must contain six finite joint/opening values")
    return value.copy()


class TimedIO:
    """Timestamp driver-call boundaries; broadcast writes do not acknowledge servo receipt."""

    def __init__(self, robot, emit: Callable, joint: str, clock=time.perf_counter_ns):
        self.robot, self.emit, self.joint, self.clock = robot, emit, joint, clock
        self.counter = 0
        self.command_event = None
        self.sent = None
        self.phase = "initial"

    def call(self, kind, trial=-1, phase="initial", target=None, due=None, period=None):
        row = {
            "event": self.counter,
            "trial": trial,
            "joint": self.joint,
            "phase": phase,
            "kind": kind,
            "scheduled_ns": due,
            "command_event": self.command_event,
            "error": "",
        }
        self.counter += 1
        if target is not None:
            row.update(zip((f"requested_{j}" for j in JOINTS), target, strict=True))
        row["start_ns"] = self.clock()
        try:
            if kind == "write":
                raw = self.robot.send(target)
                row["end_ns"] = self.clock()
                value = _vector(raw)
                self.sent, self.command_event, self.phase = value, row["event"], phase
                row["command_event"] = self.command_event
            else:
                raw = self.robot.read()
                row["end_ns"] = self.clock()
                value = _vector(raw)
                row.update(zip((f"measured_{j}" for j in JOINTS), value, strict=True))
            return value, row
        except BaseException as error:
            row["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            if "end_ns" not in row:
                row["end_ns"] = self.clock()
            row["lateness_ns"] = max(0, row["start_ns"] - due) if due is not None else 0
            row["skipped_slots"] = max(0, (row["end_ns"] - due) // period) if period else 0
            if self.sent is not None:
                row.update(zip((f"sent_{j}" for j in JOINTS), self.sent, strict=True))
            self.emit(row)


def collect_trial(io: TimedIO, trial: dict, baseline, config: StepConfig, sleep=time.sleep):
    """Absolute deadlines, command priority, skipped stale slots, and no overlapping bus calls."""
    command_period = round(1e9 / config.command_hz)
    read_period = round(1e9 / config.sample_hz)
    baseline_ticks, step_ticks, return_ticks = (
        math.ceil(seconds * config.command_hz)
        for seconds in (config.baseline_s, config.duration_s, config.return_s)
    )
    origin = io.clock()
    step_at = origin + baseline_ticks * command_period
    return_at = step_at + step_ticks * command_period
    end_at = return_at + return_ticks * command_period
    write_due = read_due = origin
    reads = {"baseline": [], "step": [], "return": []}
    writes = set()
    while io.clock() < end_at:
        now = io.clock()
        if now < min(write_due, read_due):
            sleep((min(write_due, read_due) - now) / 1e9)
            continue
        if write_due <= now:
            phase = "baseline" if now < step_at else "step" if now < return_at else "return"
            if phase == "step" and len(reads["baseline"]) < 3:
                raise RuntimeError("insufficient baseline feedback; no step was sent")
            target = trial["target"] if phase == "step" else baseline
            _, row = io.call("write", trial["trial"], phase, target, write_due, command_period)
            writes.add(phase)
            write_due += (row["skipped_slots"] + 1) * command_period
        else:
            value, row = io.call("read", trial["trial"], io.phase, due=read_due, period=read_period)
            reads[io.phase].append(value)
            read_due += (row["skipped_slots"] + 1) * read_period
    if writes != {"baseline", "step", "return"} or min(map(len, reads.values())) < 3:
        raise RuntimeError("incomplete baseline/step/return acquisition")
    initial = np.median(reads["baseline"][-5:], axis=0)
    final = np.median(reads["return"][-5:], axis=0)
    tolerance = np.array([config.return_tolerance_deg] * 5 + [1.0])
    if np.any(np.abs(final - initial) > tolerance):
        raise RuntimeError("arm did not return to its measured baseline; collection stopped")


def collect_session(
    robot,
    output: Path,
    config: StepConfig,
    check_path=None,
    metadata=None,
    clock=time.perf_counter_ns,
    sleep=time.sleep,
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    session = {
        "schema_version": 1,
        "clock": "host time.perf_counter_ns; not device timestamps",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "sent_command": "driver-returned normalized setpoint, not a servo acknowledgement",
        "units": {"arm": "degrees", "gripper": "normalized 0..100", "timestamps": "ns"},
        "config": asdict(config),
        "metadata": metadata or {},
        "status": "running",
        "trials": [],
        "completed_trials": [],
        "started_ns": clock(),
    }

    def save():
        temporary = output / "session.tmp"
        temporary.write_text(json.dumps(session, indent=2, default=str, allow_nan=False) + "\n")
        temporary.replace(output / "session.json")

    save()
    try:
        with (output / "events.csv").open("x", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=EVENT_FIELDS)
            writer.writeheader()
            io = TimedIO(robot, writer.writerow, config.joint, clock)
            baseline, _ = io.call("read")
            session["baseline_command"] = baseline.tolist()
            axis = JOINTS.index(config.joint)
            limits = ControlConfig(fps=config.command_hz)
            if (
                np.any(baseline[:5] < limits.joint_min_deg)
                or np.any(baseline[:5] > limits.joint_max_deg)
                or not limits.gripper_min <= baseline[5] <= limits.gripper_max
            ):
                raise ValueError(
                    "measured baseline is outside joint/opening limits; check calibration"
                )
            if check_path is not None:
                check_path(baseline, baseline)
            for step in config.steps_deg:
                for repeat in range(config.repeats):
                    for direction in (-1, 1):
                        target = baseline.copy()
                        target[axis] += direction * step
                        if (
                            not limits.joint_min_deg[axis]
                            <= target[axis]
                            <= limits.joint_max_deg[axis]
                        ):
                            raise ValueError(
                                "step target crosses a joint limit; reposition or reduce step"
                            )
                        if check_path is not None:
                            check_path(baseline, target)
                            check_path(target, baseline)
                        session["trials"].append(
                            {
                                "trial": len(session["trials"]),
                                "step_deg": step,
                                "repeat": repeat + 1,
                                "direction": direction,
                                "target": target.tolist(),
                            }
                        )
            save()
            for trial in session["trials"]:
                print(
                    f"Trial {trial['trial'] + 1}/{len(session['trials'])}: "
                    f"{config.joint} {trial['direction'] * trial['step_deg']:+g} deg",
                    flush=True,
                )
                collect_trial(io, trial, baseline, config, sleep)
                file.flush()
                session["completed_trials"].append(trial["trial"])
                save()
        session["status"] = "completed"
    except BaseException as error:
        session["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        session["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        session["finished_ns"] = clock()
        save()
    return session


def _stats(values):
    values = np.asarray([x for x in values if x is not None], dtype=float)
    return (
        {
            "count": len(values),
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
            "min": float(values.min()),
            "max": float(values.max()),
        }
        if len(values)
        else None
    )


def _read_time(row):
    return (int(row["start_ns"]) + int(row["end_ns"])) // 2


def analyze_trial(rows, trial, joint):
    rows = [r for r in rows if not r["error"]]
    writes = [r for r in rows if r["kind"] == "write"]
    reads = [r for r in rows if r["kind"] == "read"]
    step = next(r for r in writes if r["phase"] == "step")
    ref = int(step["start_ns"])
    before = [r for r in reads if r["phase"] == "baseline"]
    after = [r for r in reads if r["phase"] == "step"]
    before = [r for r in before if _read_time(r) >= ref - 200_000_000] or before[-3:]
    times = np.array([(_read_time(r) - ref) / 1e9 for r in after])
    initial = float(np.median([float(r[f"measured_{joint}"]) for r in before]))
    initial_std = float(np.std([float(r[f"measured_{joint}"]) for r in before]))
    initial_command = float(
        next(r for r in reversed(writes) if int(r["start_ns"]) < ref)[f"sent_{joint}"]
    )
    target = float(step[f"sent_{joint}"])
    amplitude = target - initial_command
    if abs(amplitude) < 1e-6 or len(after) < 3:
        raise ValueError("step has no command change or insufficient feedback")
    values = np.array([float(r[f"measured_{joint}"]) for r in after])
    progress = (values - initial) / amplitude

    def crossing(level):
        indices = np.flatnonzero(progress >= level)
        if not len(indices):
            return None
        index = indices[0]
        if index == 0:
            return float(times[index])
        return float(
            np.interp(level, progress[index - 1 : index + 1], times[index - 1 : index + 1])
        )

    t10, t90 = crossing(0.1), crossing(0.9)
    tolerance = max(abs(amplitude) * 0.05, 0.1)
    bad = np.flatnonzero(np.abs(values - (initial + amplitude)) > tolerance)
    settle_index = int(bad[-1] + 1) if len(bad) else 0
    settled = settle_index < len(times) and times[-1] - times[settle_index] >= 0.2
    steady = float(np.median(values[times >= times[-1] - 0.2]))
    result = {
        "trial": trial["trial"],
        "joint": joint,
        "step_deg": trial["step_deg"],
        "repeat": trial["repeat"],
        "direction": trial["direction"],
        "sent_step_deg": amplitude,
        "baseline_deg": initial,
        "baseline_std_deg": initial_std,
        "t10_s_from_tx_start": t10,
        "t90_s_from_tx_start": t90,
        "rise_10_90_s": t90 - t10 if t10 is not None and t90 is not None else None,
        "settle_s": float(times[settle_index]) if settled else None,
        "settle_tolerance_deg": tolerance,
        "overshoot_pct": float(max(0, progress.max() - 1) * 100),
        "steady_error_deg": steady - target,
        "steady_gain": (steady - initial) / amplitude,
        "step_write_duration_ms": (int(step["end_ns"]) - ref) / 1e6,
        "step_hold_s": (int(next(r for r in writes if r["phase"] == "return")["start_ns"]) - ref)
        / 1e9,
        "read_timestamp": "midpoint of host read call; not servo sample time",
    }
    for kind in ("read", "write"):
        group = [r for r in rows if r["kind"] == kind]
        stamps = np.array([int(r["start_ns"]) for r in group], dtype=np.int64)
        intervals = np.diff(stamps) / 1e6
        result[f"{kind}_effective_hz"] = float((len(stamps) - 1) * 1e9 / (stamps[-1] - stamps[0]))
        result[f"{kind}_interval_p95_ms"] = float(np.percentile(intervals, 95))
        result[f"{kind}_interval_jitter_std_ms"] = float(np.std(intervals))
        result[f"{kind}_duration_p95_ms"] = float(
            np.percentile([(int(r["end_ns"]) - int(r["start_ns"])) / 1e6 for r in group], 95)
        )
        result[f"{kind}_lateness_p95_ms"] = float(
            np.percentile([int(r["lateness_ns"]) / 1e6 for r in group], 95)
        )
        result[f"{kind}_skipped_slots"] = sum(int(r["skipped_slots"]) for r in group)
    return result


def analyze_session(output: Path, plot: bool = False):
    output = Path(output)
    session = json.loads((output / "session.json").read_text())
    with (output / "events.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    trials, excluded = [], []
    for trial in session["trials"]:
        if trial["trial"] not in session["completed_trials"]:
            excluded.append(trial["trial"])
            continue
        trial_rows = [r for r in rows if int(r["trial"]) == trial["trial"]]
        trials.append(analyze_trial(trial_rows, trial, session["config"]["joint"]))
    fields = [key for key in trials[0] if key != "read_timestamp"] if trials else ["trial"]
    with (output / "trials.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(trials)
    groups = []
    for step in session["config"]["steps_deg"]:
        for direction in (-1, 1):
            group = [r for r in trials if r["step_deg"] == step and r["direction"] == direction]
            metrics = {
                key: _stats([r[key] for r in group])
                for key in fields
                if key not in ("trial", "joint", "step_deg", "repeat", "direction")
            }
            groups.append(
                {"step_deg": step, "direction": direction, "trials": len(group), "metrics": metrics}
            )
    report = {
        "schema_version": 1,
        "status": session["status"],
        "completed_trials": len(trials),
        "excluded_trials": excluded,
        "groups": groups,
        "timing_note": "t10 includes driver write, servo dynamics and feedback timing; it is not pure transport delay.",
        "limits_note": "Small-step speed/rise measurements are not physical velocity or acceleration limits.",
        "trials": trials,
    }
    report_path = output / "analysis.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if plot and trials:
        plot_responses(output, session, rows)
        report["plot"] = "responses.png"
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def plot_responses(output, session, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = session["config"]["steps_deg"]
    joint = session["config"]["joint"]
    figure, axes = plt.subplots(
        2, len(steps), squeeze=False, figsize=(5 * len(steps), 6), layout="constrained"
    )
    for column, step in enumerate(steps):
        for line, direction in enumerate((-1, 1)):
            ax = axes[line, column]
            for trial in session["trials"]:
                if (
                    trial["trial"] not in session["completed_trials"]
                    or trial["step_deg"] != step
                    or trial["direction"] != direction
                ):
                    continue
                subset = [r for r in rows if int(r["trial"]) == trial["trial"] and not r["error"]]
                writes = [r for r in subset if r["kind"] == "write"]
                reads = [r for r in subset if r["kind"] == "read"]
                ref = int(next(r for r in writes if r["phase"] == "step")["start_ns"])
                baseline = float(writes[0][f"sent_{joint}"])
                ax.plot(
                    [(_read_time(r) - ref) / 1e9 for r in reads],
                    [float(r[f"measured_{joint}"]) - baseline for r in reads],
                    color="C0",
                    alpha=0.5,
                )
                ax.step(
                    [(int(r["start_ns"]) - ref) / 1e9 for r in writes],
                    [float(r[f"sent_{joint}"]) - baseline for r in writes],
                    where="post",
                    color="C1",
                    alpha=0.4,
                    linestyle="--",
                )
            ax.set(
                title=f"{direction * step:+g} deg",
                xlabel="Time from first step write (s)",
                ylabel="q - baseline target (deg)",
            )
            ax.axvline(0, color="gray", linewidth=0.7)
            ax.grid(alpha=0.2)
    figure.suptitle(f"{joint}: feedback (blue), sent target (orange); host timestamps")
    figure.savefig(output / "responses.png", dpi=150)
    plt.close(figure)
