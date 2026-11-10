"""Explicit native position-actuator gains; no extra servo or command filter."""

import json
from pathlib import Path

import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def gains(model):
    indices = np.array([model.actuator(name).id for name in JOINTS])
    return np.column_stack(
        (model.actuator_gainprm[indices, 0], -model.actuator_biasprm[indices, 2])
    )


def apply_gains(model, values):
    values = np.asarray(values, dtype=float)
    if values.shape != (6, 2) or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("actuator gains must be six finite, positive (kp, kv) pairs")
    indices = np.array([model.actuator(name).id for name in JOINTS])
    model.actuator_gainprm[indices, 0] = values[:, 0]
    model.actuator_biasprm[indices, 1] = -values[:, 0]
    model.actuator_biasprm[indices, 2] = -values[:, 1]


def load_gains(path: str | Path):
    payload = json.loads(Path(path).read_text())
    if payload.get("schema_version") != 1 or payload.get("joint_order") != list(JOINTS):
        raise ValueError("unsupported actuator profile or joint order")
    return np.array([[payload["kp"][i], payload["kv"][i]] for i in range(6)])


def apply_profile(model, path: str | Path):
    payload = json.loads(Path(path).read_text())
    friction = payload.get("frictionloss_nm")
    if friction is not None:
        friction = np.asarray(friction, dtype=float)
        if friction.shape != (6,) or not np.isfinite(friction).all() or np.any(friction < 0):
            raise ValueError("joint friction must contain six finite, nonnegative values")
    apply_gains(model, load_gains(path))
    if friction is not None:
        model.dof_frictionloss[[model.joint(name).dofadr[0] for name in JOINTS]] = friction
