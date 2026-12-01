import json
import shutil
from contextlib import nullcontext
from dataclasses import asdict

import numpy as np
import pytest

import sysid
from config import LEGACY_XML
from robot import hardware
from robot.sysid import (
    AXES,
    CAPTURE_SCHEMA,
    DEFAULT_JOINTS,
    EXCLUDED_NEAR,
    HOME,
    HOME_TOL,
    PERIOD_NS,
    WEAK_RESPONSE,
    Trial,
    check_return,
    check_start,
    gripper_sweeps,
    measure_trial,
    protocol,
)


class Clock:
    def __init__(self):
        self.ns = 10_000_000_000

    def sleep(self, seconds):
        self.ns += round(seconds * 1e9)

    def now(self):
        return self.ns


class FakeArm:
    def __init__(self, clock, *, jam=False, lift_home_offset=0.0):
        self.clock, self.jam = clock, jam
        self.lift_home_offset = lift_home_offset
        self.q = HOME.copy()
        self.q[AXES["shoulder_lift"]] += lift_home_offset
        self.sent = []

    def read(self):
        self.clock.sleep(0.0014)
        return self.q.copy()

    def send(self, target):
        self.clock.sleep(0.0006)
        self.sent.append(target.copy())
        if not self.jam:
            self.q = target.copy()
            if self.lift_home_offset and np.array_equal(target, HOME):
                self.q[AXES["shoulder_lift"]] += self.lift_home_offset
        return target.copy()


def test_preview_never_opens_devices_or_writes(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sysid, "collect", lambda *a: pytest.fail("not a preview!"))
    monkeypatch.setattr(hardware, "follower_port", lambda: pytest.fail("accessed USB!"))
    sysid.main([])
    assert "24 trials" in capsys.readouterr().out
    sysid.main(["--joints", "all"])
    assert "72 trials" in capsys.readouterr().out
    sysid.main(["--joints", "elbow_flex"])
    preview = capsys.readouterr().out
    assert "12 trials" in preview and "elbow_flex: home 38" in preview and "degrees" in preview
    sysid.main(["--joints", "shoulder_lift"])
    assert "shoulder_lift: home -43, fit +5, -5, +2, -2; validate ±3.5" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []
    for args in (
        ["--analyze", "session", "--execute"],
        ["--exec"],
        ["--cube", "--execute"],
        ["--joints", "all", "shoulder_lift", "--execute"],
        ["--joints", "elbow_flex", "elbow_flex", "--execute"],
        ["--joints", "typo", "--execute"],
        ["--analyze", "session", "--joints", "gripper"],
        ["--resume", "session", "--joints", "gripper"],
        ["--resume", "session", "--analyze", "session"],
    ):
        with pytest.raises(SystemExit):
            sysid.main(args)


def test_acquisition_timing_limits_and_predeclared_split():
    plan = protocol(tuple(AXES))
    lift = protocol(["shoulder_lift"])
    assert [t.delta for t in lift] == [5, -5, 2, -2, 3.5, -3.5] * 2
    assert [HOME[1] + t.delta for t in lift[:2]] == [-38, -48]
    for trial in plan:
        clock = Clock()
        arm = FakeArm(clock)
        rows = []
        measure_trial(arm, trial, 7, rows.append, clock=clock.now, sleep=clock.sleep)
        writes = [r for r in rows if r["kind"] == "write"]
        reads = [r for r in rows if r["kind"] == "read"]
        assert len(reads) == 4 * len(writes) + 1  # Final feedback after the last command.
        np.testing.assert_array_equal(np.diff([r["start_ns"] for r in writes]), 40_000_000)
        assert all(r["end_ns"] > r["start_ns"] >= r["due_ns"] for r in rows)
        commands = np.array(arm.sent)
        inactive = np.arange(6) != AXES[trial.axis]
        assert np.all(commands[:, inactive] == HOME[inactive])
        np.testing.assert_array_equal(commands[-1], HOME)
        if trial.axis != "gripper":
            angles = commands[:, AXES[trial.axis]]
            assert np.max(abs(angles - HOME[AXES[trial.axis]])) == abs(trial.delta)
            assert np.max(abs(np.diff(angles))) * 25 <= 30
            assert np.max(abs(np.diff(angles, n=2))) * 25**2 <= 150
        else:
            assert np.all((14 <= commands[:, 5]) & (commands[:, 5] <= 46))
            assert np.max(abs(np.diff(commands[:, 5]))) <= 6
    for axis in AXES:
        sequence = [16, -16, 8, -8, 12, -12] if axis == "gripper" else [5, -5, 2, -2, 3.5, -3.5]
        assert [t.delta for t in protocol([axis])] == sequence * 2
        fit = {t.delta for t in plan if t.axis == axis and t.split == "fit"}
        held = {t.delta for t in plan if t.axis == axis and t.split == "validation"}
        assert fit.isdisjoint(held) and len(held) == 2


def test_wide_sweeps_are_preview_only_then_log_both_plateaus(tmp_path, monkeypatch, capsys):
    from robot import sysid_fit as fit

    folder = tmp_path / "capture"
    monkeypatch.setattr(hardware, "follower_port", lambda: pytest.fail("unexpected USB lookup"))
    sysid.main(["--gripper-speed", "--output", str(folder)])
    assert "6 trials, ~25 s" in capsys.readouterr().out and not folder.exists()
    for flags in (["--joints", "gripper"], ["--resume", "x"], ["--analyze", "x"]):
        with pytest.raises(SystemExit):
            sysid.main(["--gripper-speed", *flags])
    clock, fit_counts = Clock(), []
    arm = FakeArm(clock)
    arm.metadata = dict
    monkeypatch.setattr(hardware, "LeRobotSO101", lambda *a, **kw: nullcontext(arm))
    monkeypatch.setattr(
        hardware, "home_robot", lambda *a, report, **kw: report.update(status="completed")
    )
    monkeypatch.setattr(sysid, "sleep", clock.sleep)
    monkeypatch.setattr(
        sysid,
        "measure_trial",
        lambda *a, **kw: measure_trial(*a, clock=clock.now, sleep=clock.sleep, **kw),
    )
    plan = gripper_sweeps()
    sysid.collect(folder, "fake", "fake", plan)
    traces = fit.load_session(folder)
    assert [tr.trial for tr in traces] == plan
    for tr in traces:
        assert tr.trial.high == (90 if tr.trial.split == "fit" else 80)
        assert tr.trial.low == (10 if tr.trial.split == "fit" else 20)
        assert np.all(tr.sent[:, :5] == HOME[:5])
        assert set(tr.sent[:, -1]) == {30, tr.trial.high, tr.trial.low}
        assert tr.sent[-1, -1] == tr.y[-1] == 30
        assert len(tr.t) == 4 * len(tr.write_t) + 1
    # Analysis cannot silently treat this as the original gain-fitting experiment.
    monkeypatch.setattr(
        "robot.gripper_speed.fit_speed", lambda *args: fit_counts.append(len(args[2]))
    )
    assert "gripper_speed" in fit.analyze(folder, folder / "fit") and fit_counts == [6]
    # A truncated/mislabeled log does not get an automatic speed candidate.
    raw = folder / "io.jsonl"
    events = [json.loads(line) for line in raw.read_text().splitlines()]
    for row in events:
        if row["trial"] == 0 and row["phase"] == "closed" and row["kind"] == "read":
            row["measured"][-1] = 78
    raw.write_text("".join(json.dumps(r) + "\n" for r in events))
    with pytest.raises(RuntimeError, match="did not settle"):
        fit.load_session(folder)


@pytest.mark.parametrize("jammed_leg", ["opening", "closing"])
def test_wide_sweep_stops_before_reversing_a_jammed_gripper(jammed_leg):
    clock, rows = Clock(), []
    trial = gripper_sweeps()[0]

    class Jammed(FakeArm):
        def send(self, target):
            self.jam = target[-1] == (trial.high if jammed_leg == "opening" else trial.low)
            return super().send(target)

    arm = Jammed(clock)
    with pytest.raises(RuntimeError, match="stalled"):
        measure_trial(arm, trial, 0, rows.append, clock=clock.now, sleep=clock.sleep)
    assert not any(
        row["kind"] == "write"
        and row["phase"] == ("close" if jammed_leg == "opening" else "return")
        for row in rows
    )


def test_jam_stops_before_any_recovery_command():
    clock = Clock()
    arm = FakeArm(clock, jam=True)
    rows = []
    with pytest.raises(RuntimeError, match="did not follow"):
        measure_trial(
            arm, Trial("gripper", -8, "fit", 1), 0, rows.append, clock=clock.now, sleep=clock.sleep
        )
    assert rows[-1]["phase"] == "return" and rows[-1]["kind"] == "read"
    assert arm.sent[-1][5] == HOME[5] - 8
    assert not any(row["phase"] == "return" and row["kind"] == "write" for row in rows)


@pytest.mark.parametrize("sign", [-1, 1])
def test_only_home_sent_when_start_already_near(sign):
    clock, rows, report = Clock(), [], {}
    arm = FakeArm(clock, lift_home_offset=sign * 1.81318681318681)
    trial = Trial("shoulder_lift", sign * 2, "fit", 1)
    measure_trial(
        arm, trial, 0, rows.append, return_report=report, clock=clock.now, sleep=clock.sleep
    )
    assert report["status"] == EXCLUDED_NEAR
    assert report["start_gap"] == pytest.approx(0.1868131868) and report["near_limit"] == 0.8
    assert len(arm.sent) == 12 and all(np.array_equal(q, HOME) for q in arm.sent)
    assert rows[-1]["phase"] == "move" and rows[-1]["kind"] == "read"
    writes = [r for r in rows if r["kind"] == "write"]
    assert clock.now() - writes[-1]["start_ns"] >= 40_000_000


@pytest.mark.parametrize("delta", [5, -5])
def test_real_start_offset_does_not_hide_a_distant_stall(delta):
    clock, rows, report = Clock(), [], {}
    arm = FakeArm(clock, jam=True, lift_home_offset=1.81318681318681)
    trial = Trial("shoulder_lift", delta, "fit", 1)
    with pytest.raises(RuntimeError, match="did not follow the excursion"):
        measure_trial(
            arm, trial, 0, rows.append, return_report=report, clock=clock.now, sleep=clock.sleep
        )
    assert report["status"] == "failed" and not report["already_near"]
    assert report["outbound_travel"] == 0 and report["outbound_quality_reference"] == 2
    assert report["outbound_signal_floor"] == pytest.approx(0.1 * min(5, report["start_gap"]))
    assert rows[-1]["kind"] == "read" and rows[-1]["phase"] == "return"
    assert arm.sent[-1][1] == HOME[1] + delta
    assert not any(r["kind"] == "write" and r["phase"] == "return" for r in rows)


def test_start_requires_stationary_home_and_all_samples_near():
    trial = Trial("shoulder_lift", 2, "fit", 1)
    q = np.tile(HOME, (6, 1))
    q[:, 1] = -41.19
    q[-1, 1] = -41.9  # Still stationary by the existing tolerance, but not consistently near.
    assert not check_start(trial, q)["already_near"]
    q[-1, 0] += 1.1
    with pytest.raises(RuntimeError, match="not stationary at home"):
        check_start(trial, q)


def test_close_start_cannot_mask_a_missed_control_deadline():
    clock, rows, report = Clock(), [], {}
    arm = FakeArm(clock, lift_home_offset=1.813)
    first_move = clock.now() + 12 * 40_000_000

    def delayed_wakeup(seconds):
        clock.sleep(seconds)
        if clock.now() == first_move:
            clock.sleep(0.05)

    with pytest.raises(RuntimeError, match="deadline missed"):
        measure_trial(
            arm,
            Trial("shoulder_lift", 2, "fit", 1),
            0,
            rows.append,
            return_report=report,
            clock=clock.now,
            sleep=delayed_wakeup,
        )
    assert "status" not in report and all(np.array_equal(q, HOME) for q in arm.sent)


@pytest.mark.parametrize(
    "delta,start,held,end",
    [  # Encoder medians from the four recorded ±2° pan excursions.
        (2, -0.7033, 1.4066, 0.3516),
        (2, 0.4396, 1.4066, 0.2637),
        (-2, 0.2637, -1.7582, -0.6154),
        (2, -0.6154, 1.4945, 0.2637),
    ],
)
def test_return_to_commanded_home_records_repeatability_offset(delta, start, held, end):
    tail = np.tile(HOME, (5, 1))
    tail[:, 0] = end
    result = check_return(Trial("shoulder_pan", delta, "fit", 1), start, held, tail)
    assert result["status"] == "passed"
    assert result["home_error"] == pytest.approx(abs(end))
    assert result["offset_from_start"] == pytest.approx(end - start)
    assert result["return_travel"] == pytest.approx(np.sign(delta) * (held - end))


@pytest.mark.parametrize(
    "end,axis,samples,status,reason",
    [
        (1.3, 0, [1.3] * 5, WEAK_RESPONSE, "weak return"),
        (
            1.5,
            0,
            [1.5] * 5,
            WEAK_RESPONSE,
            "weak return",
        ),  # Already stationary within home tolerance.
        (2.1, 0, [2.1] * 5, "failed", "moved away"),
        (-2.3, 0, [-2.3] * 5, WEAK_RESPONSE, "overshoot"),
        (0.3, 1, [-39.9] * 5, "failed", "shoulder_lift outside home tolerance"),
        (0.3, 5, [30, 33, 30, 33, 30], "failed", "gripper not stationary"),
    ],
)
def test_weak_response_is_not_an_unsafe_return(end, axis, samples, status, reason):
    tail = np.tile(HOME, (5, 1))
    tail[:, 0] = end
    tail[:, axis] = samples
    result = check_return(Trial("shoulder_pan", 2, "fit", 1), 0.0, 1.5, tail)
    assert result["status"] == status and reason in result["reason"]


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("sign", [-1, 1])
def test_all_axes_apply_same_return_rule(axis, sign):
    i = AXES[axis]
    trial = Trial(axis, sign * (8 if axis == "gripper" else 2), "fit", 1)
    held = HOME[i] + sign * 0.8 * HOME_TOL[i]
    tail = np.tile(HOME, (5, 1))
    tail[:, i] += sign * 0.6 * HOME_TOL[i]
    assert check_return(trial, HOME[i], held, tail)["status"] == WEAK_RESPONSE
    tail[:, i] = HOME[i] + sign * (HOME_TOL[i] + 0.1)
    assert check_return(trial, HOME[i], held, tail)["status"] == "failed"


def test_slow_read_logs_itself_but_sends_nothing():
    clock = Clock()
    arm = FakeArm(clock)

    def slow_read():
        clock.sleep(0.05)
        return HOME.copy()

    arm.read = slow_read
    rows = []
    with pytest.raises(RuntimeError, match="read exceeded"):
        measure_trial(arm, protocol()[0], 0, rows.append, clock=clock.now, sleep=clock.sleep)
    assert len(rows) == 1 and rows[0]["end_ns"] - rows[0]["start_ns"] == 50_000_000
    assert not arm.sent


def test_limited_bus_drops_auxiliary_reads_before_commands():
    clock = Clock()
    arm = FakeArm(clock)

    def slow_read():
        clock.sleep(0.014)
        return arm.q.copy()

    arm.read = slow_read
    rows = []
    measure_trial(arm, protocol()[0], 0, rows.append, clock=clock.now, sleep=clock.sleep)
    writes = [r for r in rows if r["kind"] == "write"]
    reads = [r for r in rows if r["kind"] == "read"]
    assert len(reads) == 2 * len(writes) + 1
    assert reads[-1]["start_ns"] > writes[-1]["end_ns"]
    np.testing.assert_array_equal(np.diff([r["start_ns"] for r in writes]), 40_000_000)


@pytest.mark.parametrize("poll_ms,oversleep_ms,bus_ms", [(10, 11.31, 1.4), (30, 1.1, 9)])
def test_aux_rechecks_lateness_and_bus_budget_after_sleep(poll_ms, oversleep_ms, bus_ms):
    clock, rows, report = Clock(), [], {}
    arm = FakeArm(clock)
    missed = clock.now() + poll_ms * 1_000_000

    def oversleep(seconds):
        clock.sleep(seconds)
        if clock.now() == missed:
            clock.sleep(oversleep_ms / 1000)

    def read():
        clock.sleep(bus_ms / 1000)
        return arm.q.copy()

    arm.read = read
    measure_trial(
        arm, protocol()[0], 0, rows.append, return_report=report, clock=clock.now, sleep=oversleep
    )
    writes = [r for r in rows if r["kind"] == "write"]
    reads = [r for r in rows if r["kind"] == "read"]
    assert report["status"] == "passed" and report["aux_reads_skipped"] == 1
    assert not any(r["due_ns"] == missed for r in reads)
    assert {r["due_ns"] for r in writes} <= {r["due_ns"] for r in reads}
    np.testing.assert_array_equal(np.diff([r["start_ns"] for r in writes]), PERIOD_NS)


def test_failed_home_never_measures_or_fits(tmp_path, monkeypatch):
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    from robot import sysid_fit

    class Device:
        def __init__(self, port, robot_id, disable_torque_on_disconnect):
            assert (port, robot_id, disable_torque_on_disconnect) == ("fake", "my_follower", False)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def metadata(self):
            return {}

        def read(self):
            return HOME + [100, 0, 0, 0, 0, 0]

        def send(self, *_):
            pytest.fail("sent after invalid initial pose")

    monkeypatch.setattr(hardware, "LeRobotSO101", Device)
    monkeypatch.setattr(sysid, "sleep", lambda _: None)
    monkeypatch.setattr(
        sysid, "measure_trial", lambda *a: pytest.fail("measured after failed home")
    )
    monkeypatch.setattr(sysid_fit, "analyze", lambda *a: pytest.fail("fit a partial capture"))
    folder = tmp_path / "session"
    with pytest.raises(ValueError, match="45 degrees"):
        sysid.main(["--execute", "--port", "fake", "--output", str(folder)])
    meta = json.loads((folder / "session.json").read_text())
    assert meta["capture_status"] == "failed" and meta["homing"]["commands_sent"] == 0
    assert not (folder / "io.jsonl").read_text()
    with pytest.raises(ValueError, match="completed"):
        sysid_fit.load_session(folder)
    with pytest.raises(FileExistsError):
        sysid.main(["--execute", "--port", "fake", "--output", str(folder)])


@pytest.mark.parametrize(
    "joint_args,jam_on_return",
    [
        ([], False),
        ([], True),
        (["--joints", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"], False),
        (["--joints", "all"], False),
    ],
)
def test_execute_homes_then_records_and_disconnects_before_fit(
    tmp_path, monkeypatch, joint_args, jam_on_return
):
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    from robot import sysid_fit

    clock = Clock()
    visits = []
    original_home = hardware.home_robot

    class Device(FakeArm):
        def __init__(self, port, robot_id, disable_torque_on_disconnect):
            super().__init__(clock)
            assert port == "mock_port" and not disable_torque_on_disconnect

        def metadata(self):
            return {}

        def send(self, target):
            if jam_on_return and self.q[0] == 5 and target[0] < self.q[0]:
                self.jam = True  # Stuck outside the home window after a successful outward move.
            return super().send(target)

        def __enter__(self):
            visits.append("connect")
            return self

        def __exit__(self, *_):
            visits.append("disconnect")

    def homing(*args, **kwargs):
        visits.append("home")
        return original_home(*args, **kwargs, clock=clock.now, sleep=clock.sleep)

    def offline(folder, output):
        visits.append("fit")
        selected = (
            list(AXES)
            if joint_args == ["--joints", "all"]
            else joint_args[1:] or list(DEFAULT_JOINTS)
        )
        traces = sysid_fit.load_session(folder)
        assert [t.trial for t in traces] == protocol(selected)
        meta = json.loads((folder / "session.json").read_text())
        assert meta["unloaded"] is True and meta["joints"] == selected
        assert meta["homing"]["status"] == "completed"
        assert len(meta["return_checks"]) == 12 * len(selected)
        assert all(r["status"] == "passed" for r in meta["return_checks"])
        return {}

    monkeypatch.setattr(hardware, "LeRobotSO101", Device)
    monkeypatch.setattr(hardware, "follower_port", lambda: "mock_port")
    monkeypatch.setattr(hardware, "home_robot", homing)
    monkeypatch.setattr(sysid, "sleep", clock.sleep)
    monkeypatch.setattr(
        sysid,
        "measure_trial",
        lambda *a, **kw: measure_trial(*a, **kw, clock=clock.now, sleep=clock.sleep),
    )
    monkeypatch.setattr(sysid_fit, "analyze", offline)
    args = ["--execute", *joint_args, "--output", str(tmp_path / "session")]
    if jam_on_return:
        with pytest.raises(RuntimeError, match="shoulder_pan outside home tolerance"):
            sysid.main(args)
        meta = json.loads((tmp_path / "session/session.json").read_text())
        assert visits == ["connect", "home", "disconnect"]
        assert meta["capture_status"] == "failed" and meta["active_trial"] == 0
        (only_check,) = meta["return_checks"]
        assert only_check["status"] == "failed" and only_check["return_travel"] == 0
    else:
        sysid.main(args)
        assert visits == ["connect", "home", "disconnect", "fit"]


def resume_rig(monkeypatch, *, fail_at=None, calibration_offset=0, fail_home=False):
    """Same clock and guarded homing as the real collector, but no serial device."""
    clock = Clock()
    visited, measured = [], []
    original_home = hardware.home_robot

    class Device(FakeArm):
        def __init__(self, port, robot_id, disable_torque_on_disconnect):
            assert (port, robot_id, disable_torque_on_disconnect) == (
                "mock_port",
                "my_follower",
                False,
            )
            super().__init__(clock)
            self.slow_at = None
            self.index = None
            self.q[0] += 4  # Even on resume, the old measured home must not be reused.

        def metadata(self):
            return {
                "lerobot_version": "test",
                "driver_config": {"port": "mock_port", "id": "my_follower"},
                "calibration": {
                    j: {"id": i, "homing_offset": calibration_offset} for j, i in AXES.items()
                },
            }

        def __enter__(self):
            visited.append("connect")
            return self

        def __exit__(self, *_):
            visited.append("disconnect")

        def read(self):
            if clock.now() == self.slow_at:
                clock.sleep(
                    0.049167
                )  # An on-time auxiliary USB call can still block: must hard-stop.
                return self.q.copy()
            return super().read()

        def send(self, target):
            echo = super().send(target)
            if self.index == 3:
                self.q[1] = HOME[1] + 0.28 * (target[1] - HOME[1])
            return echo

    def home(*args, **kwargs):
        visited.append("home")
        if fail_home:
            raise RuntimeError("mock failed to settle at home")
        return original_home(*args, **kwargs, clock=clock.now, sleep=clock.sleep)

    def measure(robot, trial, index, emit, **kw):
        assert "home" in visited
        measured.append(index)
        robot.index = index
        robot.lift_home_offset = 1.81 if index == 2 else 0  # One documented near-target skip.
        robot.slow_at = clock.now() + 10_000_000 if index == fail_at else None
        measure_trial(robot, trial, index, emit, clock=clock.now, sleep=clock.sleep, **kw)

    monkeypatch.setattr(hardware, "LeRobotSO101", Device)
    monkeypatch.setattr(hardware, "home_robot", home)
    monkeypatch.setattr(sysid, "measure_trial", measure)
    monkeypatch.setattr(sysid, "sleep", clock.sleep)
    return visited, measured


@pytest.fixture(scope="module")
def interrupted_at_32(tmp_path_factory):
    folder = tmp_path_factory.mktemp("resume-source") / "stopped"
    plan = protocol(["shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"])
    with pytest.MonkeyPatch.context() as mock:
        _, measured = resume_rig(mock, fail_at=31)
        with pytest.raises(RuntimeError, match="read exceeded"):
            sysid.collect(folder, "mock_port", "my_follower", plan)
    assert measured == list(range(32))
    return folder


def test_resume_preview_is_read_only(interrupted_at_32, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(hardware, "LeRobotSO101", lambda *a, **kw: pytest.fail("opened hardware"))
    monkeypatch.setattr(sysid, "collect", lambda *a, **kw: pytest.fail("started collection"))
    sysid.main(["--resume", str(interrupted_at_32), "--output", str(tmp_path / "unused")])
    assert (
        "31/48 finished trials; 17 remaining. Next [32/48]: wrist_flex -5"
        in capsys.readouterr().out
    )
    assert not list(tmp_path.iterdir())
    for flag in ("--port", "--robot-id"):
        with pytest.raises(SystemExit):
            sysid.main(["--resume", str(interrupted_at_32), flag, "different", "--execute"])


def test_resume_collects_only_the_suffix_and_fits_after_disconnect(
    interrupted_at_32, tmp_path, monkeypatch
):
    from robot import sysid_fit as fit

    source = interrupted_at_32
    original_log = (source / "io.jsonl").read_bytes()
    original_manifest = (source / "session.json").read_bytes()
    prefix = b"".join(
        line for line in original_log.splitlines(keepends=True) if json.loads(line)["trial"] < 31
    )
    assert len(prefix) < len(original_log)
    visited, measured = resume_rig(monkeypatch)
    destination = tmp_path / "resumed"

    def verify_before_fit(folder, output):
        assert folder == destination and output == destination / "fit"
        assert visited == ["connect", "home", "disconnect"]
        visited.append("fit")
        excluded = []
        traces = fit.load_session(folder, excluded=excluded)
        plan = protocol(["shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"])
        assert [t.trial for t in traces] == [t for i, t in enumerate(plan) if i != 2]
        assert [c["trial"] for c in excluded] == [2] and traces[2].tracking_note
        return {}

    monkeypatch.setattr(fit, "analyze", verify_before_fit)
    sysid.main(["--resume", str(source), "--execute", "--output", str(destination)])
    assert visited == ["connect", "home", "disconnect", "fit"] and measured == list(range(31, 48))
    assert (source / "io.jsonl").read_bytes() == original_log
    assert (source / "session.json").read_bytes() == original_manifest
    assert (destination / "io.jsonl").read_bytes().startswith(prefix)
    meta = json.loads((destination / "session.json").read_text())
    assert meta["resume"]["retained_trials"] == 31 and meta["capture_status"] == "completed"
    assert meta["return_checks"][:31] == json.loads(original_manifest)["return_checks"][:31]
    assert meta["homing"]["status"] == "completed" and meta["homing"]["commands_sent"] > 0
    with pytest.raises(ValueError, match="stopped"):
        fit.load_resume(destination)


@pytest.mark.parametrize("change_rig,fail_home", [(True, False), (False, True)])
def test_resume_requires_matching_rig_and_fresh_homing(
    interrupted_at_32, tmp_path, monkeypatch, change_rig, fail_home
):
    visited, measured = resume_rig(
        monkeypatch, calibration_offset=int(change_rig), fail_home=fail_home
    )
    output = tmp_path / "attempt"
    with pytest.raises((ValueError, RuntimeError), match="calibration|settle"):
        sysid.main(["--resume", str(interrupted_at_32), "--execute", "--output", str(output)])
    assert visited == ([] if change_rig else ["connect", "home", "disconnect"])
    assert not measured
    assert len(json.loads((output / "session.json").read_text())["return_checks"]) == 31
    assert not (output / "fit").exists()


def test_second_resume_uses_latest_completed_trial(interrupted_at_32, tmp_path, monkeypatch):
    from robot import sysid_fit as fit

    visited, measured = resume_rig(monkeypatch, fail_at=33)
    output = tmp_path / "stopped_again"
    with pytest.raises(RuntimeError, match="read exceeded"):
        sysid.main(["--resume", str(interrupted_at_32), "--execute", "--output", str(output)])
    assert visited == ["connect", "home", "disconnect"] and measured == [31, 32, 33]
    retry = fit.load_resume(output)
    assert len(retry.checks) == 33 and len(retry.plan[33:]) == 15


@pytest.mark.parametrize("damage", ["live", "hole", "wrong_xml", "missing_final_read", "overlap"])
def test_resume_rejects_bad_sources_before_hardware(
    interrupted_at_32, tmp_path, monkeypatch, damage
):
    from robot import sysid_fit as fit

    monkeypatch.setattr(hardware, "LeRobotSO101", lambda *a, **kw: pytest.fail("opened hardware"))
    source = tmp_path / "damaged"
    shutil.copytree(interrupted_at_32, source)
    raw, manifest = source / "io.jsonl", source / "session.json"
    meta = json.loads(manifest.read_text())
    if damage == "live":
        meta["capture_status"] = "incomplete"
    elif damage == "hole":
        meta["return_checks"][5]["status"] = "failed"
    elif damage == "wrong_xml":
        meta["xml_sha256"]["scene.xml"] = "changed"
    elif damage == "missing_final_read":
        lines = raw.read_bytes().splitlines(keepends=True)
        del lines[max(i for i, line in enumerate(lines) if json.loads(line)["trial"] == 30)]
        raw.write_bytes(b"".join(lines))
    else:
        with raw.open("a") as log:
            log.write(json.dumps({"trial": 32, "kind": "read"}) + "\n")
    fit.save_json(manifest, meta)
    with pytest.raises(ValueError):
        sysid.main(["--resume", str(source), "--execute", "--output", str(tmp_path / "new")])
    assert not (tmp_path / "new").exists()


def capture_mock(folder, plan, arm, monkeypatch, prepare=None):
    arm.metadata = dict
    monkeypatch.setattr(hardware, "LeRobotSO101", lambda *a, **kw: nullcontext(arm))
    monkeypatch.setattr(hardware, "home_robot", lambda *a, **kw: None)
    monkeypatch.setattr(sysid, "sleep", arm.clock.sleep)

    def measure(robot, trial, index, emit, **kw):
        if prepare:
            prepare(trial)
        measure_trial(robot, trial, index, emit, clock=arm.clock.now, sleep=arm.clock.sleep, **kw)

    monkeypatch.setattr(sysid, "measure_trial", measure)
    sysid.collect(folder, "fake", "fake", plan)


@pytest.mark.parametrize("skip_validation", [False, True])
def test_excluded_trials_do_not_enter_fit_or_validation(tmp_path, monkeypatch, skip_validation):
    from robot import sysid_fit as fit

    arm = FakeArm(Clock())

    def prepare(trial):
        # Replay the measured +2° start offset. Optionally also lack both +validation trials.
        arm.lift_home_offset = {2: 1.813186813, 3.5: 2.75 if skip_validation else 0}.get(
            trial.delta, 0
        )

    folder = tmp_path / "capture"
    plan = protocol(["shoulder_lift"])
    capture_mock(folder, plan, arm, monkeypatch, prepare)
    expected_skips = [
        i for i, t in enumerate(plan) if t.delta == 2 or (skip_validation and t.delta == 3.5)
    ]
    kept = [t for i, t in enumerate(plan) if i not in expected_skips]
    meta = json.loads((folder / "session.json").read_text())
    assert meta["capture_status"] == "completed" and meta["schema"] == CAPTURE_SCHEMA
    assert [
        c["trial"] for c in meta["return_checks"] if c["status"] == EXCLUDED_NEAR
    ] == expected_skips
    assert [t.trial for t in fit.load_session(folder)] == kept

    def fitter(world, traces, output):
        assert not skip_validation, (
            "do not fit or recommend gains with a held-out direction missing"
        )
        assert [t.trial for t in traces] == kept
        return {"at_nominal_delay": {"status": "keep_nominal"}}, {}

    monkeypatch.setattr(fit, "fit_axis", fitter)
    out = folder / "fit"
    settings = fit.analyze(folder, out)["shoulder_lift"]
    axis = json.loads((out / "report.json").read_text())["axes"]["shoulder_lift"]
    assert axis["used_trials"] == len(kept)
    assert [r["trial"] for r in axis["excluded_trials"]] == expected_skips
    if skip_validation:
        assert settings["status"] == "inconclusive" and "validation +" in settings["reason"]
        assert (
            json.loads((out / "candidate.json").read_text())["recommended_at_nominal_delay"] == {}
        )
    else:
        assert "at_nominal_delay" in settings
        # A skip flag alone must not make a distant, truncated trial acceptable for a refit.
        raw = folder / "io.jsonl"
        rows = [json.loads(line) for line in raw.read_text().splitlines()]
        for row in rows:
            if row["trial"] == expected_skips[0] and row["kind"] == "read":
                row["measured"] = HOME.tolist()
        raw.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with pytest.raises(ValueError, match="did not start near target"):
            fit.load_session(folder)


def test_real_short_return_and_partial_responses_continue_and_remain_in_split(
    tmp_path, monkeypatch
):
    from robot import sysid_fit as fit

    class WeakArm(FakeArm):
        def prepare(self, trial):
            self.trial, self.peaked = trial, False

        def send(self, target):
            echo = super().send(target)
            t = self.trial
            fraction = (target[1] - HOME[1]) / t.delta
            if (t.delta, t.repeat) == (2, 1):
                # The three actual encoder medians from the previously halted lift trial.
                start, peak, end = -43.120879, -41.010989, -41.538462
                self.peaked |= fraction == 1
                origin = end if self.peaked else start
                self.q[1] = origin + fraction * (peak - origin)
            elif t.repeat == 2 and t.delta in (-5, 3.5):
                self.q[1] = (
                    HOME[1] + 0.28 * fraction * t.delta
                )  # Weak but measurable, fit AND held-out.
            return echo

    arm = WeakArm(Clock())
    folder = tmp_path / "capture"
    plan = protocol(["shoulder_lift"])
    capture_mock(folder, plan, arm, monkeypatch, arm.prepare)
    meta = json.loads((folder / "session.json").read_text())
    assert meta["capture_status"] == "completed" and meta["active_trial"] == 11
    weak = [r for r in meta["return_checks"] if r["status"] == WEAK_RESPONSE]
    assert [r["trial"] for r in weak] == [2, 7, 10]
    assert weak[0]["return_travel"] == pytest.approx(0.527473)
    assert weak[0]["home_error"] == pytest.approx(1.461538)
    traces = fit.load_session(folder)
    assert [t.trial for t in traces] == plan

    monkeypatch.setattr(fit, "DELAY_GRID_MS", (0, 40, 80))
    result = fit.analyze(folder, folder / "fit")["shoulder_lift"]
    report = json.loads((folder / "fit/report.json").read_text())["axes"]["shoulder_lift"]
    assert report["used_trials"] == 12 and report["retained_weak_trials"] == 3
    flagged = [t for t in report["trials"] if t["tracking_note"]]
    assert [(t["delta"], t["split"]) for t in flagged] == [
        (2, "fit"),
        (-5, "fit"),
        (3.5, "validation"),
    ]
    assert result["checks"]["resolved_excitation"]
    assert all(
        t["rise_10_to_90_ms"] is not None for t in flagged
    )  # Quiet 28% travel is measurable.
    # Same motion but the baseline jitter is larger than 10% of the measured excursion.
    tr = traces[10]
    tr.q[tr.t < tr.write_t[12], 1] += 0.15 * (-1.0) ** np.arange((tr.t < tr.write_t[12]).sum())
    noisy = fit.response(tr)
    assert noisy["command_to_10pct_ms"] is None and noisy["rise_10_to_90_ms"] is None
    only_noisy_positive_validation = [t for t in report["trials"] if t["delta"] != 3.5] + [
        flagged[2] | noisy
    ]
    assert not fit.resolved_excitation(only_noisy_positive_validation)


def test_v3_archive_keeps_its_original_plan_and_rejects_weak_status(tmp_path, monkeypatch):
    from robot import sysid_fit as fit

    joints = ["shoulder_lift", "elbow_flex"]
    plan = protocol(joints, small_first=["elbow_flex"])
    folder = tmp_path / "historical"
    capture_mock(folder, plan, FakeArm(Clock()), monkeypatch)
    manifest = folder / "session.json"
    meta = json.loads(manifest.read_text())
    meta["schema"] = 3
    fit.save_json(manifest, meta)
    assert [t.trial for t in fit.load_session(folder)] == plan
    meta["return_checks"][1]["status"] = WEAK_RESPONSE  # Not a valid legacy outcome.
    fit.save_json(manifest, meta)
    with pytest.raises(ValueError, match="invalid trial outcome"):
        fit.load_session(folder)


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("sign", [-1, 1])
def test_nominal_replay_matches_training_step_for_step(axis, sign):
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    from robot import sysid_fit as fit
    from robot.control import JointTarget
    from task.env import SO101_CONTROL
    from task.world import World

    world = World(SO101_CONTROL, 1, 1, render_enabled=False)
    trial = Trial(axis, sign * (16 if axis == "gripper" else 5), "fit", 1)
    targets = np.array([target for _, target in trial.trajectory()])
    world.reset((0.65, 0.25, 0.015), (0.65, -0.25, 0.015), HOME)
    expected = [world.joint_state()]
    for target in targets:
        world.apply(JointTarget(target[:5], target[5]))
        assert not world.cube_contacts & world.gripper_geoms  # Payload stays away from the arm.
        assert not any(
            world.table_geom in (c.geom1, c.geom2)
            and (c.geom1 in world.gripper_geoms or c.geom2 in world.gripper_geoms)
            for c in world.data.contact[: world.data.ncon]
        )
        expected.append(world.joint_state())
    tr = fit.Trace(
        trial,
        np.arange(len(expected)) / 25,
        np.array(expected),
        np.arange(len(targets)) / 25,
        targets,
        np.zeros(len(expected)),
        np.zeros(len(targets)),
    )
    aid = world.actuators[AXES[axis]]
    kp, kd = world.model.actuator_gainprm[aid, 0], -world.model.actuator_biasprm[aid, 2]
    (predicted,) = fit.Replay(world, [tr]).simulate(kp, kd, 40)
    world.close()
    np.testing.assert_allclose(predicted, tr.y, atol=1e-4, rtol=0)


@pytest.mark.parametrize("schema", [1, 2])
def test_fit_recovers_injected_servos_on_held_out_motion(tmp_path, monkeypatch, schema):
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    from robot import sysid_fit as fit
    from task.env import SO101_CONTROL
    from task.world import ASSETS, World

    if schema == 1:
        # Original capture. Neither planted delay is representable by the 40 ms queue.
        truth = {"shoulder_pan": (175.0, 7.0, 70.0), "gripper": (300.0, 8.0, 10.0)}
    else:
        # Cover soft arm servos, including a wrist damping below the original fit floor.
        truth = {
            "shoulder_lift": (140.0, 4.5, 40),
            "elbow_flex": (70.0, 3.5, 40),
            "wrist_flex": (40.0, 2.4, 40),
            "wrist_roll": (12.11, 0.25, 40),
        }
        monkeypatch.setattr(fit, "DELAY_GRID_MS", (0, 40, 80))
    plan = protocol(tuple(truth), small_first=tuple(truth))
    # Standard protocol and I/O schema, synthetic encoders only; no physical port.
    clock = Clock()
    arm = FakeArm(clock)
    rows = []
    for i, trial in enumerate(plan):
        measure_trial(arm, trial, i, rows.append, clock=clock.now, sleep=clock.sleep)
    fit.save_json(
        tmp_path / "session.json",
        {
            "schema": schema,
            "capture_status": "completed",
            "trials": [asdict(t) for t in plan],
            "xml_sha256": fit.xml_signature(LEGACY_XML),
            **(
                {
                    "joints": list(truth),
                    "joint_order": list(AXES),
                    "home": HOME.tolist(),
                    "unloaded": True,
                    "command_hz": 25,
                }
                if schema == 2
                else {}
            ),
        },
    )
    raw = tmp_path / "io.jsonl"

    def write_rows():
        raw.write_text("".join(json.dumps(row) + "\n" for row in rows))

    write_rows()
    traces = fit.load_session(tmp_path)
    xml = {f: f.read_bytes() for f in ASSETS.rglob("*.xml")}
    for axis, params in truth.items():
        world = World(SO101_CONTROL, 1, 1, render_enabled=False, robot_xml=LEGACY_XML)
        subset = [t for t in traces if t.trial.axis == axis]
        predicted = fit.Replay(world, subset).simulate(*params)
        world.close()
        for tr, samples in zip(subset, predicted, strict=True):
            index = plan.index(tr.trial)
            reads = [r for r in rows if r["kind"] == "read" and r["trial"] == index]
            for row, value in zip(reads, samples, strict=True):
                row["measured"][AXES[axis]] = float(value)
    write_rows()
    monkeypatch.setattr(sysid, "collect", lambda *_: pytest.fail("offline refit touched hardware"))
    sysid.main(["--analyze", str(tmp_path), "--output", str(tmp_path / "fit")])
    result = json.loads((tmp_path / "fit/candidate.json").read_text())
    report = json.loads((tmp_path / "fit/report.json").read_text())
    assert set(result["axes"]) == set(truth)
    for axis, (kp, kd, delay) in truth.items():
        row = result["axes"][axis]
        assert row["status"] == "candidate", row
        assert row["fitted"]["delay_ms"] == delay
        assert row["for_25hz_queue"]["fitted"]["delay_ms"] in (0, 40, 80, 120)
        assert row["at_nominal_delay"]["fitted"]["delay_ms"] == 40
        if delay == 40:
            assert result["recommended_at_nominal_delay"][axis] == row["at_nominal_delay"]["fitted"]
        np.testing.assert_allclose([row["fitted"]["kp"], row["fitted"]["kd"]], [kp, kd], rtol=0.03)
        metrics = report["axes"][axis]
        assert metrics["validation_rmse"]["fitted"] < 0.01 * metrics["validation_rmse"]["nominal"]
        assert {r["delta"] for r in metrics["trials"] if r["split"] == "validation"} == (
            {-12, 12} if axis == "gripper" else {-3.5, 3.5}
        )
        assert (tmp_path / "fit" / f"{axis}.png").read_bytes().startswith(b"\x89PNG")
    assert not result["applied"]
    assert all(path.read_bytes() == original for path, original in xml.items())
