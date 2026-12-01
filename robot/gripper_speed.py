"""Identify only the open/close rates of the simulated gripper's internal position target."""

import json

import numpy as np

from config import SYSID_XML
from robot.sysid import gripper_sweeps
from task.world import World, xml_signature

FORMAT = "so101_unloaded_gripper_speed_v1"
RATE_BOUNDS = (10.0, 600.0)  # opening units per second, not degrees or delay


def load_candidate(path):
    candidate = json.loads(path.read_text())
    if (
        candidate.get("format") != FORMAT
        or candidate.get("status") not in ("candidate", "keep_nominal")
        or candidate.get("robot_xml") != SYSID_XML
        or candidate.get("delay_ms") != 40
        or candidate.get("xml_sha256") != xml_signature(SYSID_XML)
    ):
        raise ValueError("A/B needs a completed, identifiable 40 ms speed fit for this SysID XML")
    rates = [candidate.get(k) for k in ("opening_units_s", "closing_units_s")]
    if not all(type(v) in (float, int) and RATE_BOUNDS[0] < v < RATE_BOUNDS[1] for v in rates):
        raise ValueError("invalid fitted opening/closing rates")
    return candidate


def _legs(tr):
    phases = [p for p, _ in tr.trial.trajectory()]
    for name, start, end in (("opening", "move", "close"), ("closing", "close", "return")):
        t0, t1 = (tr.write_t[phases.index(phase)] for phase in (start, end))
        yield name, (tr.t >= t0) & (tr.t < t1)


def _travel_ms(t, y):
    """10–90% of this leg's measured travel, not the USB/command latency."""
    progress = y - y[0]
    travel = np.median(progress[-5:])
    if abs(travel) < 2:
        return None
    progress /= travel
    times = []
    for threshold in (0.1, 0.9):
        hit = np.flatnonzero((progress[:-1] >= threshold) & (progress[1:] >= threshold))
        if not len(hit):
            return None
        times.append(t[hit[0]])
    return float(1000 * (times[1] - times[0]))


def fit_speed(session, output, traces):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from scipy.optimize import least_squares

    from robot.sysid_fit import Replay, rmse, save_json
    from task.env import SO101_CONTROL

    if [t.trial for t in traces] != gripper_sweeps():
        raise ValueError("speed fitting requires the full declared fit and held-out sweeps")
    output.mkdir(parents=True, exist_ok=False)
    world = World(SO101_CONTROL, 1, 1, render_enabled=False, robot_xml=SYSID_XML)
    try:
        grip = world.actuators[-1]
        kp = float(world.model.actuator_gainprm[grip, 0])
        kd = -float(world.model.actuator_biasprm[grip, 2])
        if not np.allclose(
            [*SO101_CONTROL.joint_command_latency_s, SO101_CONTROL.gripper_command_latency_s], 0.04
        ):
            raise ValueError("speed identification requires the original 40 ms queue on all axes")
        train = [t for t in traces if t.trial.split == "fit"]
        simulator = Replay(world, train)

        def residual(log_rates):
            pred = simulator.simulate(kp, kd, 40, gripper_rates=np.exp(log_rates))
            return np.concatenate(
                [
                    (y - tr.y)[mask]
                    for tr, y in zip(train, pred, strict=True)
                    for _, mask in _legs(tr)
                ]
            )

        fit = least_squares(
            residual, np.log([100, 100]), bounds=np.log(RATE_BOUNDS), diff_step=0.001
        )
        rates = np.exp(fit.x)
        simulator = Replay(world, traces)
        basic = simulator.simulate(kp, kd, 40)
        fitted = simulator.simulate(kp, kd, 40, gripper_rates=rates)
    finally:
        world.close()

    curves = {"original": basic, "speed_limited": fitted}
    scores = {}
    for split in ("fit", "validation"):
        scores[split] = {}
        for name in ("opening", "closing"):
            scores[split][name] = {
                key: rmse(
                    np.concatenate(
                        [
                            (y - tr.y)[dict(_legs(tr))[name]]
                            for tr, y in zip(traces, curve, strict=True)
                            if tr.trial.split == split
                        ]
                    )
                )
                for key, curve in curves.items()
            }
    valid = scores["validation"]
    checks = {
        "optimizer_converged": bool(fit.success),
        "rates_identifiable": bool(np.linalg.matrix_rank(fit.jac) == 2),
        "rates_inside_bounds": bool(
            np.all((rates > RATE_BOUNDS[0] * 1.01) & (rates < RATE_BOUNDS[1] / 1.01))
        ),
        "sampling_ok": all(
            (len(t.t) - 1) / t.t[-1] >= 50
            and np.percentile(np.diff(t.t), 95) <= 0.030
            and 24 <= (len(t.write_t) - 1) / np.ptp(t.write_t) <= 26
            for t in traces
        ),
    }
    # Recommend a change only when it helps on new excursions in both directions.
    improves = all(
        v["original"] > 1e-6 and v["speed_limited"] <= 0.9 * v["original"] for v in valid.values()
    )
    status = "candidate" if improves else "keep_nominal"
    candidate = {
        "format": FORMAT,
        "status": status if all(checks.values()) else "inconclusive",
        "applied": False,
        "source_session": str(session.resolve()),
        "robot_xml": SYSID_XML,
        "xml_sha256": xml_signature(SYSID_XML),
        "delay_ms": 40,
        "kp": kp,
        "kd": kd,
        "rate_units": "internal target opening units (0-100) per second",
        "opening_units_s": float(rates[0]),
        "closing_units_s": float(rates[1]),
        "validation_rmse": valid,
        "checks": checks,
    }
    save_json(output / "candidate.json", candidate)
    trial_scores = [
        {
            "split": tr.trial.split,
            "repeat": tr.trial.repeat,
            "high": tr.trial.high,
            "low": tr.trial.low,
            "rmse": {
                leg: {"original": rmse((a - tr.y)[mask]), "speed_limited": rmse((b - tr.y)[mask])}
                for leg, mask in _legs(tr)
            },
            "travel_10_90_ms": {
                leg: {
                    key: _travel_ms(tr.t[mask], y[mask])
                    for key, y in (("measured", tr.y), ("original", a), ("speed_limited", b))
                }
                for leg, mask in _legs(tr)
            },
        }
        for tr, a, b in zip(traces, basic, fitted, strict=True)
    ]
    save_json(
        output / "report.json",
        {
            "candidate": candidate,
            "rmse_units": "opening units (0-100)",
            "rmse_by_split": scores,
            "trials": trial_scores,
        },
    )

    fig = Figure(figsize=(10, 6), constrained_layout=True)
    FigureCanvasAgg(fig)
    for ax, split in zip(fig.subplots(2, 1), ("fit", "validation"), strict=True):
        for i, tr in enumerate(traces):
            if tr.trial.split != split:
                continue
            ax.plot(
                tr.t,
                tr.y,
                color="black",
                alpha=0.5,
                label="measured" if tr.trial.repeat == 1 else None,
            )
            if tr.trial.repeat == 1:
                ax.step(tr.write_t, tr.sent[:, -1], where="post", color="0.7", label="sent")
                ax.plot(tr.t, basic[i], "--", label="A: original SysID")
                ax.plot(tr.t, fitted[i], label="B: speed only")
        ax.set(title=split, xlabel="Time from first read (s)", ylabel="Opening (0-100)")
        ax.legend()
    fig.savefig(output / "gripper_speed.png", dpi=120)
    return candidate
