"""Fit native MuJoCo PD gains to recorded, timestamped single-joint experiments."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from mujoco.rollout import Rollout

from so101.actuator import JOINTS, apply_gains, gains
from so101.env import build_model


@dataclass
class Trace:
    name: str
    run: str
    joint: str
    times: np.ndarray
    measured: np.ndarray
    command_times: np.ndarray
    commands: np.ndarray
    initial: np.ndarray
    calibration: dict
    onset_s: float = 0.2


def load_traces(root: str | Path):
    """Read actual quantized commands, including gradual returns; never invent nominal steps."""
    traces, skipped = [], []
    for file in sorted(Path(root).glob("*/*raw_measurements.csv")):
        if not any(x in file.parent.name for x in ("step_response_latency", "open_close_timing")):
            continue
        configuration = json.loads(next(file.parent.glob("*configuration.json")).read_text())
        summary = json.loads(next(file.parent.glob("*results_summary.json")).read_text())
        with file.open() as stream:
            rows = list(csv.DictReader(stream))
        reads, commands = {}, []
        for row in rows:
            if row["joint"] not in JOINTS or not row["value"]:
                continue
            axis = JOINTS.index(row["joint"])
            if row["kind"] == "read" and row["register"] == "Present_Position":
                key = (row["trial"], int(row["start_ns"]), int(row["end_ns"]))
                reads.setdefault(key, np.full(6, np.nan))[axis] = float(row["value"])
            elif row["kind"] == "command" and row["register"] == "Goal_Position":
                commands.append((int(row["end_ns"]), axis, float(row["value"]), row))
        for name, result in summary.get("steps", {}).items():
            steps = [c for c in commands if c[3]["trial"] == name and c[3]["phase"] == "step"]
            if not result.get("valid") or not steps:
                skipped.append({"run": file.parent.name, "trial": name, "reason": "no valid step"})
                continue
            onset = int(steps[0][3]["start_ns"])
            samples = sorted(
                ((a + b) // 2, values)
                for (trial, a, b), values in reads.items()
                if trial == name
                and np.isfinite(values).all()
                and (a + b) // 2 >= onset - 200_000_000
            )
            if len(samples) < 20 or samples[0][0] >= onset:
                skipped.append(
                    {"run": file.parent.name, "trial": name, "reason": "insufficient feedback"}
                )
                continue
            start, end = samples[0][0], samples[-1][0]
            initial = samples[0][1]
            target = initial.copy()
            history = [(0.0, target.copy())]
            for stamp, axis, value, _ in commands:
                if stamp > end:
                    break
                target = target.copy()
                target[axis] = value
                if stamp <= start:
                    history[0] = (0.0, target.copy())
                else:
                    history.append(((stamp - start) / 1e9, target.copy()))
            times = np.array([(t - start) / 1e9 for t, _ in samples])
            traces.append(
                Trace(
                    f"{file.parent.name}/{name}",
                    file.parent.name,
                    steps[0][3]["joint"],
                    times,
                    np.array([v for _, v in samples]),
                    np.array([t for t, _ in history]),
                    np.array([v for _, v in history]),
                    initial,
                    configuration["calibration"],
                    (onset - start) / 1e9,
                )
            )
    return traces, skipped


def split_traces(traces):
    """Reserve distinct retest recordings; otherwise reserve a run or the last trial pair."""
    training, validation = [], []
    for joint in JOINTS:
        group = [t for t in traces if t.joint == joint]
        retests = [t for t in group if t.run.startswith("verified_")]
        initial = [t for t in group if not t.run.startswith("verified_")]
        runs = sorted({t.run for t in initial})
        if initial and retests:
            train, valid = initial, retests
        elif len(runs) > 1:
            train = [t for t in initial if t.run != runs[-1]]
            valid = [t for t in initial if t.run == runs[-1]]
        elif len(group) >= 2:
            count = 2 if len(group) >= 4 else 1
            train, valid = group[:-count], group[-count:]
        else:
            train, valid = group, []
        training.extend(train)
        validation.extend(valid)
    return training, validation


class ResponseModel:
    """Replay the entire six-joint native model, with fixed, explicitly assumed delays."""

    def __init__(self, traces, delay_s=(0.04,) * 5 + (0.08,), dt=0.005, fit_friction=False):
        if not traces:
            raise ValueError("no response traces")
        self.traces = traces
        self.model = build_model()
        self.model.opt.timestep = dt
        self.original = gains(self.model)
        self.qadr = np.array([self.model.joint(name).qposadr[0] for name in JOINTS])
        self.dadr = np.array([self.model.joint(name).dofadr[0] for name in JOINTS])
        self.friction = self.model.dof_frictionloss[self.dadr].copy()
        if fit_friction:
            self.original = np.column_stack((self.original, self.friction))
        self.actuators = np.array([self.model.actuator(name).id for name in JOINTS])
        self.gripper_range = self.model.jnt_range[self.model.joint("gripper").id].copy()
        self.dt, self.delay_s = dt, np.asarray(delay_s)
        self.steps = int(np.ceil(max(t.times[-1] for t in traces) / dt))
        self.data = mujoco.MjData(self.model)
        count = min(4, len(traces))
        self.rollout = Rollout(nthread=count)
        self.rollout_data = [mujoco.MjData(self.model) for _ in range(count)]
        state_size = mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self.initial = np.zeros((len(traces), state_size))
        self.controls = np.zeros((len(traces), self.steps, self.model.nu))
        grid = np.arange(self.steps) * dt
        self.weights = []
        counts = {joint: sum(t.joint == joint for t in traces) for joint in JOINTS}
        for index, trace in enumerate(traces):
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[self.qadr] = self.native(trace.initial)
            mujoco.mj_getState(
                self.model, self.data, self.initial[index], mujoco.mjtState.mjSTATE_FULLPHYSICS
            )
            commands = self.native(trace.commands)
            for axis, actuator in enumerate(self.actuators):
                indices = (
                    np.searchsorted(trace.command_times + self.delay_s[axis], grid, side="right")
                    - 1
                )
                self.controls[index, :, actuator] = commands[np.maximum(0, indices), axis]
            self.weights.append(1 / np.sqrt(len(trace.times) * counts[trace.joint]))

    def native(self, values):
        result = np.deg2rad(values).copy()
        lo, hi = self.gripper_range
        result[..., 5] = lo + np.asarray(values)[..., 5] / 100 * (hi - lo)
        return result

    def predict(self, parameters):
        apply_gains(self.model, parameters[:, :2])
        self.model.dof_frictionloss[self.dadr] = (
            parameters[:, 2] if parameters.shape[1] == 3 else self.friction
        )
        states, _ = self.rollout.rollout(
            self.model,
            self.rollout_data,
            self.initial,
            control=self.controls,
            control_spec=mujoco.mjtState.mjSTATE_CTRL,
        )
        grid = np.arange(self.steps + 1) * self.dt
        result = []
        for i, trace in enumerate(self.traces):
            axis = JOINTS.index(trace.joint)
            values = np.r_[self.native(trace.initial)[axis], states[i, :, 1 + self.qadr[axis]]]
            result.append(np.interp(trace.times, grid, values))
        return result

    def residual(self, parameters):
        predictions = self.predict(parameters)
        return np.concatenate(
            [
                (prediction - self.native(trace.measured)[:, JOINTS.index(trace.joint)]) * weight
                for trace, prediction, weight in zip(
                    self.traces, predictions, self.weights, strict=True
                )
            ]
        )

    def metrics(self, parameters):
        rows = []
        for trace, prediction in zip(self.traces, self.predict(parameters), strict=True):
            axis = JOINTS.index(trace.joint)
            scale = 180 / np.pi if axis < 5 else 100 / np.diff(self.gripper_range)[0]
            error = (prediction - self.native(trace.measured)[:, axis]) * scale
            early = (trace.times >= trace.onset_s) & (trace.times <= trace.onset_s + 0.5)
            rows.append(
                {
                    "trace": trace.name,
                    "joint": trace.joint,
                    "unit": "degree" if axis < 5 else "gripper_0_100",
                    "rmse": float(np.sqrt(np.mean(error**2))),
                    "first_0p5s_rmse": float(np.sqrt(np.mean(error[early] ** 2))),
                    "tail_error": float(np.mean(error[trace.times >= trace.times[-1] - 0.5])),
                }
            )
        return rows

    def close(self):
        self.rollout.close()


def fit_gains(response, joints=JOINTS, max_evaluations=50):
    from scipy.optimize import least_squares

    axes = [JOINTS.index(name) for name in joints]
    base = response.original.copy()
    columns = base.shape[1]

    def unpack(value):
        parameters = base.copy()
        parameters[axes] = np.exp(value.reshape(-1, columns))
        return parameters

    def residual(value):
        return response.residual(unpack(value))

    candidates = [base[axes].copy()]
    for kp in (5, 20, 80, 250):
        for kv in (0.1, 1, 5, 20):
            candidate = base[axes].copy()
            candidate[:, :2] = [kp, kv]
            candidates.append(candidate)
    if columns == 3:
        candidates.extend(
            np.tile([kp, 1, friction], (len(axes), 1))
            for kp in (5, 20, 80)
            for friction in (0.2, 0.5)
        )
    scored = [
        (float(np.mean(residual(np.log(candidate).ravel()) ** 2)), candidate)
        for candidate in candidates
    ]
    _, initial = min(scored, key=lambda item: item[0])
    lower, upper = [0.5, 0.01], [1000, 100]
    if columns == 3:
        lower.append(1e-4)
        upper.append(2.94)
    result = least_squares(
        residual,
        np.log(initial).ravel(),
        bounds=(np.tile(np.log(lower), len(axes)), np.tile(np.log(upper), len(axes))),
        max_nfev=max_evaluations,
        diff_step=1e-3,
    )
    best = unpack(result.x)
    initial_parameters = base.copy()
    initial_parameters[axes] = initial
    if np.mean(response.residual(initial_parameters) ** 2) < np.mean(response.residual(best) ** 2):
        best = initial_parameters
    return best, {
        "optimizer_success": bool(result.success),
        "optimizer_message": result.message,
        "evaluations": int(result.nfev),
        "jacobian_rank": int(np.linalg.matrix_rank(result.jac)),
        "parameters": len(result.x),
        "bounds_kp": [0.5, 1000],
        "bounds_kv": [0.01, 100],
    }
