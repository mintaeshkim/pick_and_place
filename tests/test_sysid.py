"""Exercise timing, partial-log recovery, and response metrics without a physical arm."""

import csv
import json
import subprocess
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from envs.so101_state.hardware import LeRobotSO101
from envs.so101_state.sysid import JOINTS, StepConfig, analyze_session, collect_session


class Clock:
    def __init__(self):
        self.ns = 10_000_000_000

    def __call__(self):
        return self.ns

    def sleep(self, seconds):
        self.ns += round(seconds * 1e9)


class Servo:
    """First-order plant with a command delay and quantized targets; every bus call costs time."""

    def __init__(self, clock, *, read_s=0.002, tau=0.1, delay_s=0.04, failure=None):
        self.clock, self.read_s, self.tau, self.delay_s = clock, read_s, tau, delay_s
        self.failure = failure
        self.reads = 0
        self.calls = []
        self.position = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 40.0])
        self.target = self.position.copy()
        self.pending = []
        self.last_ns = clock()

    def advance(self, until, target):
        elapsed = (until - self.last_ns) / 1e9
        self.position = target + (self.position - target) * np.exp(-elapsed / self.tau)
        self.last_ns = until

    def read(self):
        start = self.clock()
        self.clock.sleep(self.read_s)
        self.reads += 1
        self.calls.append(("read", start, self.clock()))
        if self.failure and self.reads == 20:
            raise self.failure("simulated feedback loss")
        while self.pending and self.pending[0][0] <= self.clock():
            due, target = self.pending.pop(0)
            self.advance(due, self.target)
            self.target = target
        self.advance(self.clock(), self.target)
        return self.position.copy()

    def send(self, target):
        start = self.clock()
        self.clock.sleep(0.001)
        self.calls.append(("write", start, self.clock()))
        sent = np.round(target, 1)
        self.pending.append((self.clock() + round(self.delay_s * 1e9), sent))
        return sent


def collect(output, *, config=None, **plant):
    clock = Clock()
    servo = Servo(clock, **plant)
    config = config or StepConfig(repeats=2, baseline_s=0.3, duration_s=1.0, return_s=1.0)
    session = collect_session(servo, output, config, clock=clock, sleep=clock.sleep)
    with (output / "events.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    return session, rows, servo


def test_repeated_steps_record_exact_driver_boundaries_and_hold_other_joints(tmp_path):
    session, rows, servo = collect(tmp_path)
    assert session["status"] == "completed"
    assert len(session["completed_trials"]) == 4
    assert [(t["repeat"], t["direction"]) for t in session["trials"]] == [
        (1, -1),
        (1, 1),
        (2, -1),
        (2, 1),
    ]
    assert [(r["kind"], int(r["start_ns"]), int(r["end_ns"])) for r in rows] == servo.calls
    assert all(int(a["end_ns"]) <= int(b["start_ns"]) for a, b in pairwise(rows))
    writes = [r for r in rows if r["kind"] == "write"]
    assert all(
        float(r[f"sent_{j}"]) == (40 if j == "gripper" else 0) for r in writes for j in JOINTS[1:]
    )
    for trial in session["trials"]:
        commands = [r for r in writes if int(r["trial"]) == trial["trial"]]
        assert np.diff([int(r["start_ns"]) for r in commands]).tolist() == [40_000_000] * (
            len(commands) - 1
        )
    for row in rows[1:]:
        command = rows[int(row["command_event"])]
        assert command["kind"] == "write"
        assert row["sent_shoulder_pan"] == command["sent_shoulder_pan"]
    report = analyze_session(tmp_path)
    assert report["completed_trials"] == 4
    for result in report["trials"]:
        assert 0.046 < result["t10_s_from_tx_start"] < 0.057
        assert result["rise_10_90_s"] == pytest.approx(0.1 * np.log(9), abs=0.015)
        assert abs(result["steady_error_deg"]) < 0.01
        assert result["settle_s"] is not None
        assert result["write_effective_hz"] == pytest.approx(25)
        assert result["read_effective_hz"] == pytest.approx(100, abs=1)
    assert all(group["trials"] == 2 for group in report["groups"])
    assert all(group["metrics"]["t10_s_from_tx_start"]["count"] == 2 for group in report["groups"])


def test_slow_reads_skip_stale_slots_without_catch_up_bursts(tmp_path):
    _, rows, _ = collect(tmp_path, read_s=0.027)
    report = analyze_session(tmp_path)
    assert all(r["read_effective_hz"] < 40 for r in report["trials"])
    assert sum(int(r["skipped_slots"]) for r in rows if r["kind"] == "read") > 0
    for kind in ("read", "write"):
        group = [r for r in rows if r["kind"] == kind and r["trial"] == "0"]
        for first, second in pairwise(group):
            assert int(second["scheduled_ns"]) > int(first["end_ns"])
            assert int(second["start_ns"]) >= int(second["scheduled_ns"])
    assert any(int(r["lateness_ns"]) > 0 for r in rows)


@pytest.mark.parametrize(
    "failure,status", [(OSError, "failed"), (KeyboardInterrupt, "interrupted")]
)
def test_failed_io_preserves_timestamps_and_excludes_incomplete_trial(tmp_path, failure, status):
    with pytest.raises(failure):
        collect(tmp_path, failure=failure)
    session = json.loads((tmp_path / "session.json").read_text())
    with (tmp_path / "events.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert session["status"] == status
    assert rows[-1]["error"].startswith(failure.__name__)
    assert int(rows[-1]["end_ns"]) > int(rows[-1]["start_ns"])
    assert all(r["phase"] != "step" for r in rows)
    report = analyze_session(tmp_path)
    assert report["completed_trials"] == 0
    assert report["excluded_trials"] == [0, 1, 2, 3]


def test_all_paths_preflight_before_first_write_and_rejected_paths_never_move(tmp_path):
    clock = Clock()
    servo = Servo(clock)
    checks = []

    def reject(start, target):
        assert not any(c[0] == "write" for c in servo.calls)
        checks.append(target.copy())
        if target[0] > 0:
            raise RuntimeError("unsafe path")

    with pytest.raises(RuntimeError, match="unsafe path"):
        collect_session(
            servo,
            tmp_path,
            StepConfig(repeats=1),
            check_path=reject,
            clock=clock,
            sleep=clock.sleep,
        )
    assert len(checks) == 4  # baseline, negative step, return, positive step
    assert [c[0] for c in servo.calls] == ["read"]


def test_joint_limit_rejected_without_clipping_or_writes(tmp_path):
    clock = Clock()
    servo = Servo(clock)
    servo.position[0] = servo.target[0] = 109.5
    with pytest.raises(ValueError, match="joint limit"):
        collect_session(servo, tmp_path, StepConfig(repeats=1), clock=clock, sleep=clock.sleep)
    assert [c[0] for c in servo.calls] == ["read"]


def test_nonreturning_arm_stops_before_next_trial(tmp_path):
    config = StepConfig(
        repeats=2, baseline_s=0.3, duration_s=1.0, return_s=0.04, return_tolerance_deg=0.05
    )
    with pytest.raises(RuntimeError, match="did not return"):
        collect(tmp_path, config=config, delay_s=0)
    session = json.loads((tmp_path / "session.json").read_text())
    assert session["completed_trials"] == []
    with (tmp_path / "events.csv").open(newline="") as file:
        assert {r["trial"] for r in csv.DictReader(file)} == {"-1", "0"}


def test_unresponsive_servo_reports_missing_crossings_as_null(tmp_path):
    collect(tmp_path, tau=float("inf"))
    report = analyze_session(tmp_path)
    for trial in report["trials"]:
        assert trial["t10_s_from_tx_start"] is None
        assert trial["t90_s_from_tx_start"] is None
        assert trial["rise_10_90_s"] is None
        assert trial["settle_s"] is None
        assert trial["steady_gain"] == 0
    assert "NaN" not in (tmp_path / "analysis.json").read_text()


def test_sent_setpoints_and_static_error_are_distinct_from_requested_targets(tmp_path):
    clock = Clock()
    servo = Servo(clock, delay_s=0)
    servo.position[0] = servo.target[0] = 0.04
    collect_session(servo, tmp_path, StepConfig(repeats=1), clock=clock, sleep=clock.sleep)
    with (tmp_path / "events.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert any(
        r["requested_shoulder_pan"] != r["sent_shoulder_pan"] for r in rows if r["kind"] == "write"
    )
    report = analyze_session(tmp_path)
    assert [r["sent_step_deg"] for r in report["trials"]] == [-1, 1]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"steps_deg": ()},
        {"steps_deg": (float("nan"),)},
        {"steps_deg": (0.0,)},
        {"steps_deg": (6.0,)},
        {"sample_hz": 20},
        {"repeats": 0},
        {"command_hz": 0},
        {"duration_s": float("inf")},
        {"joint": "gripper"},
    ],
)
def test_invalid_collection_plan_is_rejected(kwargs):
    with pytest.raises(ValueError):
        StepConfig(**kwargs)


def test_existing_session_not_overwritten(tmp_path):
    collect(tmp_path)
    original = (tmp_path / "events.csv").read_bytes()
    with pytest.raises(FileExistsError):
        collect(tmp_path)
    assert (tmp_path / "events.csv").read_bytes() == original


def test_hardware_adapter_returns_driver_setpoint_and_rejects_invalid_command():
    class Driver:
        def send_action(self, action):
            return {key: round(value, 1) for key, value in action.items()}

    robot = LeRobotSO101.__new__(LeRobotSO101)
    robot.robot = Driver()
    assert robot.send(np.full(6, 0.123)).tolist() == [0.1] * 6
    with pytest.raises(ValueError):
        robot.send(np.full(6, float("nan")))


def test_cli_dry_run_and_offline_analysis_need_no_device(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "measure_servo_response.py"
    result = subprocess.run(
        [sys.executable, str(script), "--output", str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Dry run only" in result.stdout
    assert not list(tmp_path.iterdir())
    collect(tmp_path)
    result = subprocess.run(
        [sys.executable, str(script), "--analyze", str(tmp_path), "--no-plot"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Analyzed 4 completed trials" in result.stdout
