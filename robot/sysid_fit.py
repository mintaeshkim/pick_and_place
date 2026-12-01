"""Fit a local effective position servo to timestamped, unloaded hardware responses."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from mujoco import rollout
from scipy.optimize import least_squares

from config import LEGACY_XML, SYSID_XML
from robot.sysid import (
    AXES,
    CAPTURE_SCHEMA,
    COMMAND_HZ,
    DEFAULT_JOINTS,
    EXCLUDED_NEAR,
    FEEDBACK_HZ,
    FINISHED_TRIAL,
    HOME,
    PERIOD_NS,
    WEAK_RESPONSE,
    GripperSweep,
    Trial,
    check_start,
    gripper_sweeps,
    leg_progress,
    protocol,
    settled_opening,
    units,
)
from task.env import SO101_CONTROL
from task.world import World, advance_gripper, xml_signature

DELAY_GRID_MS = tuple(range(0, 121, 10))
CONTROL_DELAYS_MS = tuple(range(0, 121, 1000 // COMMAND_HZ))
# Scale the original XML gains. Both ranges must cover the measured low-gain wrist servos.
GAIN_SCALES = ((1 / 32, 1 / 32), (4.0, 4.0))


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n")


@dataclass
class Trace:
    trial: Trial
    t: np.ndarray  # feedback midpoints, seconds since the first read midpoint
    q: np.ndarray  # six measured axes, deployment units
    write_t: np.ndarray  # send midpoints, same clock
    sent: np.ndarray  # six targets echoed by the driver
    read_ms: np.ndarray
    write_ms: np.ndarray
    tracking_note: str = ""  # Safe, complete weak responses stay in their declared split.

    @property
    def y(self):
        return self.q[:, AXES[self.trial.axis]]


def _session_plan(meta):
    schema = meta.get("schema")
    if schema not in (1, 2, 3, CAPTURE_SCHEMA):
        raise ValueError("unknown unloaded SysID protocol")
    if schema == 1:
        joints = DEFAULT_JOINTS
    else:
        if (
            meta.get("unloaded") is not True
            or not isinstance(meta.get("joints"), list)
            or meta.get("joint_order") != list(AXES)
            or meta.get("home") != HOME.tolist()
            or meta.get("command_hz") != COMMAND_HZ
        ):
            raise ValueError("unexpected unloaded SysID protocol or joint coordinates")
        joints = meta["joints"]
    # Only old file formats need a special order: v3 changed shoulder_lift first.
    small_first = [j for j in joints if schema <= 2 or (schema == 3 and j != "shoulder_lift")]
    mode = meta.get("protocol", "small_steps")
    if mode == "gripper_speed_v1" and schema == CAPTURE_SCHEMA and joints == ["gripper"]:
        plan = gripper_sweeps()
        robot_xml = SYSID_XML
    elif mode == "small_steps":
        plan = protocol(joints, small_first=small_first)
        robot_xml = LEGACY_XML
    else:
        raise ValueError("unknown unloaded SysID protocol")
    if meta.get("trials") != [asdict(s) for s in plan]:
        raise ValueError("capture differs from its declared fit/validation split")
    if meta.get("xml_sha256") != xml_signature(robot_xml):
        raise ValueError(
            "scene/robot XML differs from the capture; use the original scene to refit"
        )
    return plan


def _read_events(folder, count, *, resume=False):
    """On resume, snapshot only committed rows; the interrupted trial remains in its source."""
    events = [[] for _ in range(count)]
    prefix = bytearray()
    previous = -1
    last_allowed = count if resume else count - 1
    with (folder / "io.jsonl").open("rb") as log:
        for line in log:
            row = json.loads(line)
            index = row.get("trial")
            if (
                type(index) is not int
                or not 0 <= index <= last_allowed
                or index < previous
                or index > previous + 1
            ):
                raise ValueError("unexpected trial order in capture")
            previous = index
            if resume and index == count:
                continue  # Never mix any part of this attempt with its retry.
            if "error" in row or row.get("kind") not in ("read", "write"):
                raise ValueError("invalid trial number or failed I/O in capture")
            events[index].append(row)
            if resume:
                if not line.endswith(b"\n"):
                    raise ValueError("incomplete log line in retained trial")
                prefix.extend(line)
    return events, bytes(prefix)


def _validated_traces(schema, plan, checks, events, excluded=None):
    if schema >= 3 and len(checks) != len(plan):
        raise ValueError("missing trial outcomes")
    result = []
    for index, (spec, rows) in enumerate(zip(plan, events, strict=True)):
        reads = [x for x in rows if x["kind"] == "read"]
        writes = [x for x in rows if x["kind"] == "write"]
        expected = list(spec.trajectory())
        skip, note = False, ""
        if schema >= 3:
            check = checks[index]
            allowed = FINISHED_TRIAL if schema == CAPTURE_SCHEMA else ("passed", EXCLUDED_NEAR)
            if check.get("trial") != index or check.get("status") not in allowed:
                raise ValueError(f"missing or invalid trial outcome: {spec}")
            if check["status"] == WEAK_RESPONSE:
                note = check["reason"]
            skip = check["status"] == EXCLUDED_NEAR
            if skip:
                expected = [(phase, q) for phase, q in expected if phase == "baseline"]
        if (
            len(reads) < len(expected)
            or len(writes) != len(expected)
            or [x["phase"] for x in writes] != [p for p, _ in expected]
            or not np.allclose(
                [x["sent"] for x in writes], [target for _, target in expected], atol=0.5, rtol=0
            )
        ):
            raise ValueError(f"incomplete or wrong command trajectory: {spec}")

        def series(items, field):
            start, end = np.array([(x["start_ns"], x["end_ns"]) for x in items], dtype=np.int64).T
            mid = start + (end - start) // 2
            values = np.asarray([x[field] for x in items], float)
            if (
                np.any(end < start)
                or np.any(np.diff(mid) <= 0)
                or values.shape != (len(items), 6)
                or not np.isfinite(values).all()
            ):
                raise ValueError("invalid timestamps or joint values")
            return mid, values, (end - start) / 1e6

        r, q, read_ms = series(reads, "measured")
        w, sent, write_ms = series(writes, "sent")
        if w[0] < r[0] or w[-1] > r[-1] or np.max(np.diff(r)) > 100_000_000:
            raise ValueError("insufficient feedback coverage for this trial")
        if schema == CAPTURE_SCHEMA:
            slots = {(x["due_ns"], x["phase"]) for x in reads}
            if (
                not all((x["due_ns"], x["phase"]) in slots for x in writes)
                or not np.all(np.diff([x["due_ns"] for x in writes]) == PERIOD_NS)
                or not np.allclose(
                    [x["requested"] for x in writes], [q for _, q in expected], atol=1e-8, rtol=0
                )
            ):
                raise ValueError(f"wrong command or missing primary feedback: {spec}")
            if not skip and (
                reads[-1]["phase"] != "rest"
                or reads[-1]["due_ns"] != writes[-1]["start_ns"] + PERIOD_NS
                or reads[-1]["start_ns"] < writes[-1]["end_ns"]
            ):
                raise ValueError(f"missing final home feedback: {spec}")
        if skip:
            # Recheck the exact encoder samples used live; a truncated or stalled trial
            # must never be silently reclassified as a harmless close start.
            ticks = {x["due_ns"] for x in writes}
            baseline = [
                x["measured"] for x in reads if x["phase"] == "baseline" and x["due_ns"] in ticks
            ]
            if (
                len(baseline) != len(expected)
                or reads[-1]["phase"] != "move"
                or any(x["phase"] != "baseline" for x in reads[:-1])
            ):
                raise ValueError(f"incomplete start feedback for excluded trial: {spec}")
            start = check_start(spec, [*baseline[-5:], reads[-1]["measured"]])
            if not start["already_near"]:
                raise ValueError(f"excluded trial did not start near target: {spec}")
            if excluded is not None:
                excluded.append({"trial": index, **asdict(spec), "status": EXCLUDED_NEAR, **start})
            continue
        if isinstance(spec, GripperSweep):
            primary = {r["due_ns"]: r["measured"] for r in reads}
            for phase, next_phase, goal in (
                ("baseline", "move", HOME[-1]),
                ("hold", "close", spec.high),
                ("closed", "return", spec.low),
                ("rest", None, HOME[-1]),
            ):
                samples = [primary[w["due_ns"]] for w in writes if w["phase"] == phase]
                after = next(
                    (primary[w["due_ns"]] for w in writes if w["phase"] == next_phase),
                    reads[-1]["measured"],
                )
                settled_opening([*samples, after], goal)
        result.append(
            Trace(spec, (r - r[0]) / 1e9, q, (w - r[0]) / 1e9, sent, read_ms, write_ms, note)
        )
    return result


def load_session(folder, *, excluded=None):
    meta = json.loads((folder / "session.json").read_text())
    if meta.get("capture_status") != "completed":
        raise ValueError("expected a completed unloaded SysID session")
    plan = _session_plan(meta)
    events, _ = _read_events(folder, len(plan))
    return _validated_traces(meta["schema"], plan, meta.get("return_checks", []), events, excluded)


@dataclass
class ResumePoint:
    source: Path
    meta: dict
    plan: list[Trial]
    checks: list[dict]
    raw_prefix: bytes


def rig_identity(hardware):
    """Compare actual calibration and driver settings, not the path of a calibration file."""
    config = hardware.get("driver_config")
    calibration = hardware.get("calibration")
    if (
        not hardware.get("lerobot_version")
        or not isinstance(config, dict)
        or not config.get("id")
        or not config.get("port")
        or not isinstance(calibration, dict)
        or set(calibration) != set(AXES)
        or not all(
            isinstance(c, dict) and "homing_offset" in c and "id" in c for c in calibration.values()
        )
    ):
        raise ValueError("missing follower identity or six-axis calibration; cannot resume")
    return (
        hardware["lerobot_version"],
        calibration,
        {k: v for k, v in config.items() if k != "calibration_dir"},
    )


def load_resume(folder):
    """Read-only. Resume an explicitly stopped current-protocol measurement, never a live run."""
    folder = folder.resolve()
    meta = json.loads((folder / "session.json").read_text())
    if (
        meta.get("schema") != CAPTURE_SCHEMA
        or meta.get("capture_status") not in ("failed", "interrupted")
        or meta.get("stage") != "measurement"
        or meta.get("homing", {}).get("status") != "completed"
        or meta.get("feedback_target_hz") != FEEDBACK_HZ
    ):
        raise ValueError(
            "resume requires a stopped current-protocol measurement after successful homing"
        )
    plan = _session_plan(meta)
    _, _, driver = rig_identity(meta.get("hardware", {}))
    if (meta.get("port"), meta.get("robot_id")) != (driver["port"], driver["id"]):
        raise ValueError("saved follower identity differs from capture")
    checks = meta.get("return_checks")
    if not isinstance(checks, list) or len(checks) > len(plan):
        raise ValueError("missing or invalid saved trial outcomes")
    done = 0
    for i, check in enumerate(checks):
        if not isinstance(check, dict) or check.get("trial") != i:
            raise ValueError("noncontiguous saved trial outcomes")
        if check.get("status") in FINISHED_TRIAL:
            done += 1
        elif i != len(checks) - 1 or check.get("status") not in ("not_reached", "failed"):
            raise ValueError("partial trial must be last")
    if done == len(plan):
        raise ValueError("no remaining trials; do not repeat physical motion")
    if "active_trial" in meta and meta["active_trial"] not in (len(checks) - 1, done):
        raise ValueError("active trial disagrees with the saved outcomes")
    events, prefix = _read_events(folder, done, resume=True)
    _validated_traces(CAPTURE_SCHEMA, plan[:done], checks[:done], events)
    return ResumePoint(folder, meta, plan, checks[:done], prefix)


class Replay:
    """Restart at the measured pose, then free-run the shared model with recorded ZOH commands."""

    def __init__(self, world, traces):
        self.world, self.traces = world, traces
        self.axis = AXES[traces[0].trial.axis]
        self.aid = world.actuators[self.axis]
        m = world.model
        dt = m.opt.timestep
        self.times = np.arange(int(np.ceil(max(tr.t[-1] for tr in traces) / dt)) + 1) * dt
        spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.initial = np.empty((len(traces), mujoco.mj_stateSize(m, spec)))
        self.targets = []
        for i, tr in enumerate(traces):
            world.reset((0.65, 0.25, 0.015), (0.65, -0.25, 0.015), tr.q[0])
            mujoco.mj_getState(m, world.data, self.initial[i], spec)
            self.targets.append(np.stack([world.to_mujoco(q) for q in [HOME, *tr.sent]]))
        self.controls = {}

    def simulate(self, kp, kd, delay_ms, *, gripper_rates=None):
        w, m = self.world, self.world.model
        m.actuator_gainprm[self.aid, 0] = kp
        m.actuator_biasprm[self.aid, 1:3] = -kp, -kd
        if delay_ms not in self.controls:
            # Bypass World.apply's 25-Hz queue: insert the candidate delay exactly ONCE.
            delays = np.array(
                [*SO101_CONTROL.joint_command_latency_s, SO101_CONTROL.gripper_command_latency_s]
            )
            delays[self.axis] = delay_ms / 1000
            at = self.times[:-1, None] - delays
            ctrl = np.zeros((len(self.traces), len(at), m.nu))
            for i, (tr, targets) in enumerate(zip(self.traces, self.targets, strict=True)):
                index = np.searchsorted(tr.write_t, at + 1e-12, side="right")
                ctrl[i][:, w.actuators] = targets[index, np.arange(6)]
            self.controls[delay_ms] = ctrl
        ctrl = self.controls[delay_ms]
        if gripper_rates is not None:
            if self.axis != AXES["gripper"]:
                raise ValueError("the speed fit only applies to the gripper")
            ctrl = ctrl.copy()  # Never change the cached, delayed A controls.
            increments = w.gripper_increments(gripper_rates)
            prev = self.initial[:, 1 + w.qadr[5]]
            for i in range(ctrl.shape[1]):
                prev = advance_gripper(prev, ctrl[:, i, self.aid], increments)
                ctrl[:, i, self.aid] = prev
        states, _ = rollout.rollout(m, w.data, self.initial, control=ctrl)
        if not np.isfinite(states).all() or np.any(np.diff(states[:, :, 0], axis=1) <= 0):
            raise ValueError("MuJoCo replay diverged")
        # FULLPHYSICS starts with time, then qpos. Rollout outputs are AFTER each 5 ms step.
        q = states[:, :, 1 + w.qadr[self.axis]]
        if self.axis == AXES["gripper"]:
            q = 100 * (q - w.position_low[5]) / (w.position_high[5] - w.position_low[5])
        else:
            q = np.rad2deg(q)
        return [
            np.interp(tr.t, self.times, np.r_[tr.y[0], row])
            for tr, row in zip(self.traces, q, strict=True)
        ]


def rmse(residual):
    return float(np.sqrt(np.mean(np.square(residual))))


def response(tr):
    """Observed command-to-10% and 10–90% of settled *measured* travel (not wire latency)."""
    axis = AXES[tr.trial.axis]
    target = tr.sent[:, axis]
    phases = np.array([p for p, _ in tr.trial.trajectory()])
    direction = np.sign(tr.trial.delta)
    home = np.median(target[phases == "baseline"])
    peak = np.median(target[phases == "hold"])
    outward = np.isin(phases, ["move", "hold"]) & ((target - home) * direction > 0.02)
    inward = np.isin(phases, ["return", "rest"]) & ((peak - target) * direction > 0.02)
    t0, t1 = tr.write_t[np.flatnonzero(outward)[0]], tr.write_t[np.flatnonzero(inward)[0]]
    baseline = tr.y[(tr.t >= t0 - 0.16) & (tr.t < t0)]
    y0 = float(np.median(baseline))
    y1 = float(np.median(tr.y[(tr.t >= t1 - 0.16) & (tr.t < t1)]))
    rising = (tr.t >= t0) & (tr.t < t1)
    noise = float(np.ptp(baseline))
    travel, floor = leg_progress(y0, peak, y1, tr.trial.delta, noise)

    def crossing(fraction):
        if travel <= floor or fraction * travel <= noise:
            return None
        passed = ((tr.y - y0) * np.sign(peak - y0) >= fraction * travel) & rising
        indices = np.flatnonzero(passed[:-1] & passed[1:])  # Require two consecutive samples.
        return float((tr.t[indices[0]] - t0) * 1000) if len(indices) else None

    t10, t90 = crossing(0.1), crossing(0.9)
    return {
        "start": y0,
        "settled": y1,
        "baseline_span": noise,
        "target": float(HOME[axis] + tr.trial.delta),
        "command_to_10pct_ms": t10,
        "command_to_90pct_ms": t90,
        "rise_10_to_90_ms": None if t90 is None or t10 is None else t90 - t10,
        "feedback_hz": float((len(tr.t) - 1) / tr.t[-1]),
        "command_hz": float((len(tr.write_t) - 1) / (tr.write_t[-1] - tr.write_t[0])),
        "command_gap_p95_ms": float(np.percentile(np.diff(tr.write_t) * 1000, 95)),
        "feedback_gap_p95_ms": float(np.percentile(np.diff(tr.t) * 1000, 95)),
        "read_p95_ms": float(np.percentile(tr.read_ms, 95)),
        "write_p95_ms": float(np.percentile(tr.write_ms, 95)),
    }


def resolved_excitation(trials):
    """A flagged weak trace need not resolve rise time; both signs/splits still need evidence."""
    covered = {
        (t["split"], np.sign(t["delta"])) for t in trials if t["rise_10_to_90_ms"] is not None
    }
    required = {(split, sign) for split in ("fit", "validation") for sign in (-1, 1)}
    return required <= covered and all(
        t["rise_10_to_90_ms"] is not None or t["tracking_note"] for t in trials
    )


def fit_axis(world, traces, folder):
    axis = traces[0].trial.axis
    aid = world.actuators[AXES[axis]]
    m = world.model
    nominal_k = np.array([m.actuator_gainprm[aid, 0], -m.actuator_biasprm[aid, 2]])
    nominal_delay = [
        *SO101_CONTROL.joint_command_latency_s,
        SO101_CONTROL.gripper_command_latency_s,
    ][AXES[axis]] * 1000
    train = [t for t in traces if t.trial.split == "fit"]
    replay = Replay(world, train)
    obs = np.concatenate([t.y for t in train])
    candidates = []
    lower, upper = np.log(GAIN_SCALES)
    for delay in DELAY_GRID_MS:

        def residual(log_scale, delay=delay):
            return np.concatenate(replay.simulate(*(nominal_k * np.exp(log_scale)), delay)) - obs

        # Fit only the two gains. A bound hit is not a measurement.
        fit = least_squares(residual, np.zeros(2), bounds=(lower, upper), max_nfev=48, ftol=1e-8)
        kp, kd = nominal_k * np.exp(fit.x)
        s = np.linalg.svd(fit.jac, compute_uv=False)
        candidates.append(
            {
                "kp": float(kp),
                "kd": float(kd),
                "delay_ms": delay,
                "fit_rmse": rmse(fit.fun),
                "converged": bool(fit.success),
                "interior": bool(
                    np.all(np.minimum(fit.x - lower, upper - fit.x) > 0.01 * (upper - lower))
                ),
                "distinguishable_gains": bool(s[-1] > max(s[0] / 1000, 1e-8)),
            }
        )
    candidates.sort(key=lambda c: c["fit_rmse"])
    best = candidates[0]
    deployable = [c for c in candidates if c["delay_ms"] in CONTROL_DELAYS_MS]
    all_replay = Replay(world, traces)
    basic = all_replay.simulate(*nominal_k, nominal_delay)
    fitted = all_replay.simulate(best["kp"], best["kd"], best["delay_ms"])
    tick = deployable[0]
    tick_prediction = (
        fitted if best is tick else all_replay.simulate(tick["kp"], tick["kd"], tick["delay_ms"])
    )
    fixed = next(c for c in deployable if c["delay_ms"] == nominal_delay)
    fixed_prediction = (
        tick_prediction
        if fixed is tick
        else all_replay.simulate(fixed["kp"], fixed["kd"], fixed["delay_ms"])
    )
    # Restore the original in-memory actuator before the next independent axis fit.
    m.actuator_gainprm[aid, 0] = nominal_k[0]
    m.actuator_biasprm[aid, 1:3] = -nominal_k
    by_trial = [
        asdict(t.trial)
        | response(t)
        | {
            "tracking_note": t.tracking_note,
            "nominal_rmse": rmse(n - t.y),
            "fitted_rmse": rmse(f - t.y),
        }
        for t, n, f in zip(traces, basic, fitted, strict=True)
    ]

    def scores(split, pred=fitted, sign=0):
        idx = [
            i
            for i, t in enumerate(traces)
            if t.trial.split == split and (not sign or np.sign(t.trial.delta) == sign)
        ]
        return {
            k: rmse(np.concatenate([p[i] - traces[i].y for i in idx]))
            for k, p in (("nominal", basic), ("fitted", pred))
        }

    def validate(winner, pred, runner_up=None):
        valid = scores("validation", pred)
        directions = {
            k: scores("validation", pred, s) for k, s in (("positive", 1), ("negative", -1))
        }
        checks = {
            "sufficient_feedback": all(
                t["feedback_hz"] >= 50
                and t["feedback_gap_p95_ms"] <= 30
                and 24 <= t["command_hz"] <= 26
                for t in by_trial
            ),
            "resolved_excitation": resolved_excitation(by_trial),
            "optimizer_converged": winner["converged"],
            "gains_inside_bounds": winner["interior"],
            "gains_separable": winner["distinguishable_gains"],
        }
        if runner_up is not None:  # A fixed 40 ms deployment delay is not an estimated parameter.
            checks["delay_below_search_ceiling"] = winner["delay_ms"] < max(DELAY_GRID_MS)
            checks["distinct_delay"] = runner_up["fit_rmse"] > winner["fit_rmse"] * 1.02 + 1e-8
        improves = (
            valid["nominal"] > 1e-8
            and valid["fitted"] <= 0.9 * valid["nominal"]
            and all(d["fitted"] <= d["nominal"] for d in directions.values())
        )
        status = "candidate" if improves else "keep_nominal"
        if not all(checks.values()):
            status = "inconclusive"
        return {
            "status": status,
            "fitted": {k: winner[k] for k in ("kp", "kd", "delay_ms")},
            "validation_rmse": valid,
            "validation_by_direction": directions,
            "checks": checks,
        }

    settings = validate(best, fitted, candidates[1])
    settings["nominal"] = {"kp": nominal_k[0], "kd": nominal_k[1], "delay_ms": nominal_delay}
    settings["for_25hz_queue"] = validate(tick, tick_prediction, deployable[1])
    settings["at_nominal_delay"] = validate(fixed, fixed_prediction)
    observed = {}
    for sign, direction in (
        (1, "opening" if axis == "gripper" else "positive"),
        (-1, "closing" if axis == "gripper" else "negative"),
    ):
        trials = [t for t in by_trial if np.sign(t["delta"]) == sign]
        observed[direction] = {}
        for name in (
            "command_to_10pct_ms",
            "command_to_90pct_ms",
            "rise_10_to_90_ms",
            "feedback_hz",
        ):
            values = [t[name] for t in trials if t[name] is not None]
            observed[direction][name] = float(np.median(values)) if values else None
    curves = {f"fitted at fixed {nominal_delay:g} ms": fixed_prediction}
    if best is not fixed:
        curves[f"free-delay fit ({best['delay_ms']} ms)"] = fitted
    plot_axis(folder / f"{axis}.png", traces, basic, curves)
    return settings, {
        "unit": units(axis),
        "training_rmse": scores("fit"),
        "validation_rmse": settings["validation_rmse"],
        "validation_by_direction": settings["validation_by_direction"],
        "observed_medians": observed,
        "delay_profile": candidates,
        "trials": by_trial,
    }


def plot_axis(path, traces, basic, curves):
    fig = Figure(figsize=(11, 6), constrained_layout=True)
    FigureCanvasAgg(fig)
    traces_axis = traces[0].trial.axis
    for row, split in enumerate(("fit", "validation")):
        for col, sign in enumerate((1, -1)):
            i = max(
                (
                    i
                    for i, t in enumerate(traces)
                    if t.trial.split == split and np.sign(t.trial.delta) == sign
                ),
                key=lambda i: abs(traces[i].trial.delta),
            )
            tr = traces[i]
            ax = fig.add_subplot(2, 2, row * 2 + col + 1)
            ax.step(
                tr.write_t, tr.sent[:, AXES[traces_axis]], where="post", color=".6", label="sent"
            )
            ax.plot(tr.t, tr.y, ".", color="black", markersize=2, zorder=3, label="measured")
            ax.plot(tr.t, basic[i], "--", label="original XML + nominal delay")
            for label, predictions in curves.items():
                ax.plot(tr.t, predictions[i], label=label)
            ax.set(
                title=f"{split}: {tr.trial.delta:+g}", xlabel="time (s)", ylabel=units(traces_axis)
            )
            if row == col == 0:
                ax.legend(fontsize=8)
    fig.suptitle(f"{traces_axis}: same issued commands, free-running predictions")
    fig.savefig(path, dpi=130)


def analyze(session: Path, output: Path):
    excluded = []
    traces = load_session(session, excluded=excluded)
    meta = json.loads((session / "session.json").read_text())
    if meta.get("protocol") == "gripper_speed_v1":
        from robot.gripper_speed import fit_speed

        if excluded or meta.get("homing", {}).get("status") != "completed":
            raise ValueError("speed fitting requires confirmed homing and all six complete sweeps")
        return {"gripper_speed": fit_speed(session, output, traces)}
    axes = meta.get("joints", DEFAULT_JOINTS)
    output.mkdir(parents=True, exist_ok=False)
    # The unloaded protocol compares against the original 250/5 actuators.
    world = World(SO101_CONTROL, 1, 1, render_enabled=False, robot_xml=LEGACY_XML)
    settings, report = {}, {}
    try:
        for axis in axes:
            subset = [t for t in traces if t.trial.axis == axis]
            missing = [
                f"{split} {label}"
                for split in ("fit", "validation")
                for sign, label in ((1, "+"), (-1, "-"))
                if not any(
                    t.trial.split == split and np.sign(t.trial.delta) == sign for t in subset
                )
            ]
            counts = {
                "used_trials": len(subset),
                "retained_weak_trials": sum(bool(t.tracking_note) for t in subset),
                "excluded_trials": [row for row in excluded if row["axis"] == axis],
            }
            if missing:
                settings[axis] = {
                    "status": "inconclusive",
                    "reason": "missing usable trials: " + ", ".join(missing),
                }
                report[axis] = settings[axis] | counts
                continue
            print(f"Fitting {axis}; validating on unseen amplitudes …", flush=True)
            settings[axis], report[axis] = fit_axis(world, subset, output)
            report[axis].update(counts)
    finally:
        world.close()
    recommended = {
        axis: row["at_nominal_delay"]["fitted"]
        for axis, row in settings.items()
        if row.get("at_nominal_delay", {}).get("status") == "candidate"
    }
    save_json(
        output / "candidate.json",
        {
            "applied": False,
            "unloaded": True,
            "axes": settings,
            "recommended_at_nominal_delay": recommended,
        },
    )
    save_json(
        output / "report.json",
        {
            "mujoco": mujoco.__version__,
            "source": str(session.resolve()),
            "command_timestamp": "host send midpoint; feedback at read midpoint",
            "delay_grid_ms": DELAY_GRID_MS,
            "task_delay_grid_ms": CONTROL_DELAYS_MS,
            "gain_scale_bounds_kp_kd": GAIN_SCALES,
            "gain_units": "MuJoCo position servo kp/kv; torque per radian and per radian/second",
            "axes": report,
        },
    )
    return settings
