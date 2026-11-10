import csv
import json

import mujoco
import numpy as np
import pytest

from so101.actuator import JOINTS, apply_gains, gains
from so101.actuator_fit import ResponseModel, Trace, fit_gains, load_traces, split_traces
from so101.env import build_model


def test_trace_loader_uses_sent_values_and_keeps_gradual_return(tmp_path):
    root = tmp_path / "step_response_latency_shoulder_pan_test"
    root.mkdir()
    (root / "test_configuration.json").write_text(json.dumps({"calibration": {}}))
    (root / "test_results_summary.json").write_text(
        json.dumps({"steps": {"trial_1": {"valid": True}}})
    )
    rows = []
    for i in range(61):
        t = 10_000_000_000 + i * 10_000_000
        for axis, joint in enumerate(JOINTS):
            rows.append(
                {
                    "trial": "trial_1",
                    "phase": "pre" if i < 20 else "step",
                    "kind": "read",
                    "joint": joint,
                    "register": "Present_Position",
                    "start_ns": t,
                    "end_ns": t + 1_000_000,
                    "value": 30 if axis == 5 else 0,
                    "requested": "",
                }
            )
    for t, phase, value, requested in [
        (9_900_000_000, "pre", 0, 0),
        (10_200_000_000, "step", 1.93, 2),
        (10_450_000_000, "return", 0.9, 1),
        (10_550_000_000, "return", 0.1, 0.15),
    ]:
        rows.append(
            {
                "trial": "trial_1",
                "phase": phase,
                "kind": "command",
                "joint": "shoulder_pan",
                "register": "Goal_Position",
                "start_ns": t,
                "end_ns": t + 500_000,
                "value": value,
                "requested": requested,
            }
        )
    rows.sort(key=lambda row: int(row["start_ns"]))
    with (root / "test_raw_measurements.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    traces, skipped = load_traces(tmp_path)
    assert not skipped and len(traces) == 1
    np.testing.assert_allclose(traces[0].commands[:, 0], [0, 1.93, 0.9, 0.1])
    assert traces[0].times[0] == 0


@pytest.mark.parametrize("friction", [None, 0.2])
def test_native_replay_agrees_with_independent_step_loop_and_gains_are_effective(friction):
    model = build_model()
    data = mujoco.MjData(model)
    qadr = np.array([model.joint(joint).qposadr[0] for joint in JOINTS])
    initial = np.array([0, -43, 38, 55, 0, 30.0])
    q = np.deg2rad(initial)
    lo, hi = model.jnt_range[model.joint("gripper").id]
    q[5] = lo + initial[5] / 100 * (hi - lo)
    data.qpos[qadr] = q
    data.ctrl[:] = q
    truth = gains(model)
    truth[0] = [17, 0.8]
    apply_gains(model, truth)
    if friction is not None:
        dadr = [model.joint(name).dofadr[0] for name in JOINTS]
        model.dof_frictionloss[dadr[0]] = friction
        truth = np.column_stack((truth, model.dof_frictionloss[dadr]))
    samples = [initial.copy()]
    for step in range(120):
        data.ctrl[0] = q[0] + (np.deg2rad(2) if step >= 28 else 0)
        mujoco.mj_step(model, data)
        values = np.rad2deg(data.qpos[qadr])
        values[5] = (data.qpos[qadr[5]] - lo) / (hi - lo) * 100
        samples.append(values)
    commands = np.array([initial.copy(), initial + [2, 0, 0, 0, 0, 0]])
    trace = Trace(
        "recording/trial",
        "recording",
        "shoulder_pan",
        np.arange(121) * 0.005,
        np.array(samples),
        np.array([0, 0.1]),
        commands,
        initial,
        {},
    )
    replay = ResponseModel([trace], fit_friction=friction is not None)
    try:
        np.testing.assert_allclose(
            replay.predict(truth)[0], np.deg2rad(np.array(samples)[:, 0]), atol=1e-9
        )
        assert np.linalg.norm(replay.residual(truth)) < 1e-8
        assert np.linalg.norm(replay.residual(replay.original)) > 1e-3
        if friction is None:
            pytest.importorskip("scipy")
            fitted, _ = fit_gains(replay, joints=("shoulder_pan",), max_evaluations=20)
            assert np.linalg.norm(replay.residual(fitted)) < 1e-5
        training, validation = split_traces(
            [
                trace,
                Trace(
                    **(trace.__dict__ | {"run": "verified_later", "name": "verified_later/trial"})
                ),
            ]
        )
        assert training == [trace] and validation[0].run == "verified_later"
        with pytest.raises(ValueError, match="positive"):
            apply_gains(model, np.zeros((6, 2)))
    finally:
        replay.close()
