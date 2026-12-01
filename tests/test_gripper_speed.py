import json
from types import SimpleNamespace

import numpy as np
import pytest

import eval as evaluation
from config import LEGACY_XML, SYSID_XML
from robot.control import JointTarget
from robot.gripper_speed import fit_speed, load_candidate
from robot.sysid import HOME, gripper_sweeps
from robot.sysid_fit import Replay, Trace
from task.env import SO101_CONTROL
from task.world import World, xml_signature


def test_only_the_delayed_gripper_target_changes_and_reset_clears_it():
    w = World(SO101_CONTROL, 1, 1, False, robot_xml=SYSID_XML)
    try:
        start = (0.65, 0.25, 0.015), (0.65, -0.25, 0.015)
        arm = HOME[:5] + [2, 0, 0, 0, 0]
        gain, bias = w.model.actuator_gainprm.copy(), w.model.actuator_biasprm.copy()
        for rates, expected in ((None, [30, 90, 90, 10]), ((100, 150), [30, 34, 38, 32])):
            w.gripper_step_limits = None if rates is None else w.gripper_increments(rates)
            w.reset(*start)
            for i, (goal, opening) in enumerate(zip((90, 90, 10, 10), expected, strict=True)):
                w.apply(JointTarget(arm, goal))
                np.testing.assert_allclose(
                    w.data.ctrl[w.actuators],
                    w.to_mujoco(np.r_[HOME[:5] if i == 0 else arm, opening]),
                    atol=1e-10,
                )
        w.reset(*start)
        np.testing.assert_allclose(w.data.ctrl[w.actuators], w.to_mujoco(HOME))
        np.testing.assert_array_equal(w.model.actuator_gainprm, gain)
        np.testing.assert_array_equal(w.model.actuator_biasprm, bias)
        for rates in ((0, 40), (float("nan"), 100), (20,), (120, -20)):
            with pytest.raises(ValueError, match="rates"):
                w.gripper_increments(rates)
    finally:
        w.close()


def test_known_speed_recovery_and_replay_matches_policy_plant(tmp_path):
    traces = []
    for tr in gripper_sweeps():
        sent = np.array([q for _, q in tr.trajectory()])
        t = np.arange(4 * len(sent) + 1) / 100
        traces.append(
            Trace(
                tr,
                t,
                np.tile(HOME, (len(t), 1)),
                np.arange(len(sent)) / 25,
                sent,
                np.zeros_like(t),
                np.zeros(len(sent)),
            )
        )
    rates = (126.0, 92.0)
    w = World(SO101_CONTROL, 1, 1, False, robot_xml=SYSID_XML)
    try:
        grip = w.actuators[-1]
        kp, kd = w.model.actuator_gainprm[grip, 0], -w.model.actuator_biasprm[grip, 2]
        sim = Replay(w, traces)
        original = sim.simulate(kp, kd, 40)
        y = sim.simulate(kp, kd, 40, gripper_rates=rates)
        np.testing.assert_array_equal(sim.simulate(kp, kd, 40), original)
        for tr, measured in zip(traces, y, strict=True):
            tr.q[:, -1] = measured
        w.gripper_step_limits = w.gripper_increments(rates)
        w.reset((0.65, 0.25, 0.015), (0.65, -0.25, 0.015))
        actual = [w.joint_state()[-1]]
        for cmd in traces[0].sent:
            w.apply(JointTarget(cmd[:5], cmd[-1]))
            actual.append(w.joint_state()[-1])
        np.testing.assert_allclose(actual, y[0][::4], atol=1e-4)
    finally:
        w.close()
    output = tmp_path / "fit"
    profile = fit_speed(tmp_path, output, traces)
    assert profile["status"] == "candidate" and profile["delay_ms"] == 40
    assert profile["kp"] == kp and profile["kd"] == kd
    np.testing.assert_allclose(
        [profile["opening_units_s"], profile["closing_units_s"]], rates, rtol=0.01
    )
    assert load_candidate(output / "candidate.json") == profile
    report = json.loads((output / "report.json").read_text())
    assert len(report["trials"]) == 6 and (output / "gripper_speed.png").stat().st_size > 0
    for leg in ("opening", "closing"):
        assert profile["validation_rmse"][leg]["speed_limited"] < 0.05
        assert report["trials"][0]["travel_10_90_ms"][leg]["measured"] > 100
    for edit in (
        {"delay_ms": 0},
        {"xml_sha256": xml_signature(LEGACY_XML)},
        {"status": "inconclusive"},
        {"closing_units_s": -1},
    ):
        path = tmp_path / "invalid.json"
        path.write_text(json.dumps({**profile, **edit}))
        with pytest.raises(ValueError):
            load_candidate(path)


def test_ab_pairs_all_seeds_and_refuses_mismatched_reset(tmp_path, monkeypatch):
    class Env:
        def __init__(self):
            self.world = SimpleNamespace(gripper_increments=tuple, gripper_step_limits=None)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def reset(self, seed):
            self.seed, self.steps = seed, 0
            return {"actor": seed}, {}

        def step(self, action):
            assert action == self.seed
            self.steps += 1
            original = self.world.gripper_step_limits is None
            return (
                {},
                0,
                True,
                False,
                {"picked": True, "is_success": original or self.seed % 2 == 0},
            )

    policy = SimpleNamespace(
        metadata={
            "training_step": 650_000,
            "task_config": {"robot_xml": SYSID_XML},
            "source_sha256": "test",
        },
        control=SO101_CONTROL,
        action_observation=lambda x: x,
    )
    profile = {"opening_units_s": 120, "closing_units_s": 90}
    monkeypatch.setattr(evaluation, "make_eval_env", lambda p: Env())
    monkeypatch.setattr(evaluation, "_reset_signature", lambda env: str(env.seed))
    output = tmp_path / "ab"
    report = evaluation.evaluate_speed_ab(policy, output, profile)
    assert report["seeds"] == list(range(1_000_000, 1_000_100))
    assert len((output / "episodes.jsonl").read_text().splitlines()) == 200
    assert report["metrics"]["paired_counts"]["placement"] == {
        "A_only": 50,
        "B_only": 0,
        "both": 50,
        "neither": 0,
    }
    assert report["metrics"]["delta_pp_B_minus_A"] == {"lift": 0, "placement": -50}
    monkeypatch.setattr(
        evaluation, "_reset_signature", lambda env: str(env.world.gripper_step_limits)
    )
    with pytest.raises(RuntimeError, match="unmatched reset"):
        evaluation.evaluate_speed_ab(policy, tmp_path / "bad", profile, seeds=[1_000_000])
    assert not (tmp_path / "bad/comparison.json").exists()
    policy.metadata["training_step"] = 870_000
    with pytest.raises(ValueError, match="650k"):
        evaluation.evaluate_speed_ab(policy, tmp_path / "other", profile)
