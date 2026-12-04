"""No camera or motor is opened by these recorder checks."""

import json
import sys
from collections import Counter
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from demos import real
from robot.cameras import RGBFrame


class Clock:
    ns = 1_000_000_000

    def __call__(self):
        return self.ns

    def sleep(self, seconds):
        self.ns += round(seconds * 1e9)


class Camera:
    def __init__(self, clock, index, *, native=False):
        self.clock, self.index = clock, index
        self.shape = real.RENDER_SIZES[real.CAMERAS[index]] if native else (3, 4 + index)
        self.metadata = {"name": real.WRIST_MODEL if not index else "D435i"}
        self.age = 0

    @property
    def received(self):
        return self.clock() // 33_333_333

    def latest(self):
        ts = self.received * 33_333_333
        color = (self.received + 21 * self.index) % 251
        return RGBFrame(
            np.full((*self.shape, 3), color, np.uint8),
            ts - self.age,
            self.received,
            ts / 1e6 if self.index else None,
            "device" if self.index else "host_arrival",
        )


class Rig:
    def __init__(self, *, native=False):
        self.clock = Clock()
        self.sent = []
        self.leader = SimpleNamespace(read=self.read_leader)
        self.robot = SimpleNamespace(read=self.read_robot, send=self.send, metadata=dict)
        self.cameras = {v: Camera(self.clock, i, native=native) for i, v in enumerate(real.CAMERAS)}
        self.leader_read_ms = 1

    def read_robot(self):
        self.clock.sleep(0.001)
        return real.HOME.copy()  # A servo reading is NOT the returned command.

    def read_leader(self):
        self.clock.sleep(self.leader_read_ms / 1000)
        q = real.HOME.copy()
        if self.sent:
            sign = 1 if len(self.sent) % 120 < 60 else -1
            q[[0, 1, 2, 3, 5]] = [
                110 * sign,
                95 * sign,
                -95 * sign,
                85 * sign,
                100 if sign > 0 else 0,
            ]
        q[4] = 35 if not self.sent else -25  # Independent roll; no start-angle match needed.
        return q

    def send(self, target):
        self.clock.sleep(0.001)
        echoed = target.copy()
        echoed[5] += 1e-8 if target[5] < 100 else -1e-8
        self.sent.append(echoed)
        return echoed

    def record(self, limit=250, stop=lambda: False):
        return real.capture(
            self.leader,
            self.robot,
            self.cameras,
            stop,
            limit=limit,
            clock=self.clock,
            sleep=self.clock.sleep,
        )


class TrackingRig(Rig):
    """Follower tracks targets; the leader can start anywhere, then move one chosen joint."""

    def __init__(self, initial):
        super().__init__()
        self.q = initial.copy()
        self.steer(0, 0)

    def steer(self, axis, distance):
        self.axis, self.distance, self.reads = axis, distance, 0

    def read_robot(self):
        self.clock.sleep(0.001)
        return self.q.copy()

    def read_leader(self):
        self.clock.sleep(self.leader_read_ms / 1000)
        q = real.HOME + [16, 11, -18, -12, 35, 0]
        if self.reads >= 2:
            q[self.axis] += self.distance
        self.reads += 1
        return q

    def send(self, target):
        self.q = super().send(target)
        return self.q.copy()


def test_25hz_horizontal_controller_limits_and_actual_history():
    r = Rig()
    obs, cmd = r.record()
    sent = np.stack(r.sent)
    assert len(cmd) == 250 and len(obs) == 250 + real.TAIL and real.TAIL == 14
    np.testing.assert_array_equal([c["sent"] for c in cmd], sent)
    assert sent[1, 4] < sent[0, 4] and sent[1, 0] > sent[0, 0]
    assert np.all(sent[:, :5] >= real.CONTROL.joint_min_deg) and np.all(
        sent[:, :5] <= real.CONTROL.joint_max_deg
    )
    v = np.diff(np.vstack([real.HOME[:5], sent[:, :5]]), axis=0) * 25
    accel = np.diff(np.vstack([np.zeros(5), v]), axis=0) * 25
    assert np.all(np.abs(v) <= np.asarray(real.CONTROL.max_velocity_deg_s) + 1e-7)
    assert np.all(np.abs(accel) <= np.asarray(real.CONTROL.max_acceleration_deg_s2) + 1e-7)
    assert np.max(np.abs([c["action"] for c in cmd])) <= 1
    assert cmd[1]["action"].shape == (6,) and cmd[1]["action"].tolist() == [1, 1, -1, 1, -1, 1]
    assert sent[0, 5] != cmd[0]["requested"][5]
    for i, o in enumerate(obs):
        np.testing.assert_array_equal(
            o["command_history"][0], real.HOME if i == 0 else sent[min(i, 250) - 1]
        )
        if i < 250:
            assert o["follower_read_ns"][1] <= cmd[i]["send_ns"][0] < cmd[i]["send_ns"][1]
            assert all(f.received_ns <= cmd[i]["send_ns"][0] for f in o["frames"].values())
    np.testing.assert_array_equal(np.diff([o["scheduled_ns"] for o in obs]), real.PERIOD)


@pytest.mark.parametrize("horizontal", [True, False])
def test_unrecorded_return_from_far_holds_jaws_and_stops_inside_guard(horizontal):
    start = real.HOME.copy()
    if horizontal:
        start[[0, 4]] += 65
    else:  # A newly powered-on wrist can be at 0°, not at the recorded horizontal orientation.
        start[4] = 0
    start[5] = 77
    r = TrackingRig(start)
    r.steer([0, 4] if horizontal else 4, -80)
    real.guide_return(
        r.leader, r.robot, r.cameras, lambda: False, clock=r.clock, sleep=r.clock.sleep
    )
    sent = np.stack(r.sent)
    positions = np.vstack([start[:5], sent[:, :5]])
    assert all(real.home_error(p) > real.HOME_MAX_TRAVEL_DEG for p in positions[:-1])
    assert real.home_error(r.q) <= real.HOME_MAX_TRAVEL_DEG and real.home_error(r.q) > 43
    v = np.diff(positions, axis=0) * 25
    a = np.diff(np.vstack([np.zeros(5), v]), axis=0) * 25
    assert np.abs(v).max() <= 15 + 1e-6 and np.abs(a).max() <= 30 + 1e-6
    np.testing.assert_allclose(sent[:, 5], start[5], atol=1e-6)
    if horizontal:
        np.testing.assert_allclose(sent[:, 4], sent[:, 0] - 90)


@pytest.mark.parametrize("end", ["pause", "camera", "serial", "deadline", "tracking"])
def test_guided_return_clutches_without_jump_and_stops_on_fault(end):
    start = real.HOME + [60, 0, 0, 0, 60, 0]
    r = TrackingRig(start)
    if end == "camera":
        r.cameras["wrist"].age = 101_000_000
    if end == "serial":
        r.leader.read = lambda: np.full(6, np.nan)
    if end == "deadline":
        r.leader_read_ms = 45
    if end == "tracking":
        r.steer(0, -70)
        r.robot.read = lambda: start.copy()  # Blocked joint: don't keep integrating targets.
    if end == "pause":
        real.guide_return(
            r.leader, r.robot, r.cameras, lambda: r.reads >= 8, clock=r.clock, sleep=r.clock.sleep
        )
    else:
        with pytest.raises((RuntimeError, ValueError)):
            real.guide_return(
                r.leader, r.robot, r.cameras, lambda: False, clock=r.clock, sleep=r.clock.sleep
            )
    if end != "tracking":
        assert not r.sent
    else:
        assert 0 < len(r.sent) < 50


def test_return_reports_the_axis_if_feedback_crosses_limit_after_start():
    inside = real.HOME.copy()
    inside[2] = 96.79  # Previously printed as 97°, but still a valid setup reading.
    outside = inside.copy()
    outside[2] = 96.84
    r = TrackingRig(inside)
    reads = iter((inside, inside, outside))
    r.robot.read = lambda: next(reads)
    with pytest.raises(ValueError, match=r"elbow_flex=96\.840°.*\[-96\.8, 96\.8\]°"):
        real.guide_return(
            r.leader, r.robot, r.cameras, lambda: False, clock=r.clock, sleep=r.clock.sleep
        )
    assert not r.sent


def test_recording_picks_up_four_arm_axes_but_keeps_gripper_absolute():
    r = TrackingRig(real.HOME)
    r.steer(0, 24)
    obs, commands = r.record(limit=10)
    assert commands[0]["leader"][0] == 16
    np.testing.assert_allclose(commands[0]["sent"], real.HOME, atol=1e-6)
    assert commands[-1]["sent"][0] > 0
    assert obs[0]["command_history"][0, 0] == 0
    with pytest.raises(ValueError, match="jaw opening"):
        real.check_start(real.HOME + [0, 0, 0, 0, 0, 35], real.HOME)
    n = len(r.sent)
    assert r.record(stop=lambda: True) == ([], []) and len(r.sent) == n


@pytest.mark.parametrize("far", [True, False])
def test_stopped_return_prompt_never_moves_without_enter(far, monkeypatch):
    start = real.HOME + [65, 0, 0, 0, 65, 0] if far else real.HOME
    r = TrackingRig(start)
    monkeypatch.setattr("builtins.input", lambda _: "q")
    assert not real.prepare_take(r.leader, r.robot, r.cameras, "left")
    assert not r.sent


def test_cube_setup_and_rating_require_fresh_explicit_input(monkeypatch):
    r = TrackingRig(real.HOME)
    monkeypatch.setattr(real, "home_robot", lambda *args, **kwargs: None)
    # A key already pressed during movement/confirmation must not authorize the next stage.
    flushes = []
    monkeypatch.setattr(real.sys, "stdin", SimpleNamespace(isatty=lambda: True, fileno=lambda: 7))
    monkeypatch.setattr(real.termios, "tcflush", lambda fd, queue: flushes.append((fd, queue)))
    keys = iter(["", "q", "typo", "r"])
    monkeypatch.setattr("builtins.input", lambda _: next(keys))
    assert not real.prepare_take(r.leader, r.robot, r.cameras, "far")
    assert real.ask("rate: ", ("", "r", "q")) == "r"
    assert flushes == [(7, real.termios.TCIFLUSH)] * 3 and not r.sent


def test_lossless_file_and_read_only_confirmation(tmp_path):
    r = Rig(native=True)
    obs, cmd = r.record(stop=lambda: len(r.sent) == 4)
    path = tmp_path / "left-01.npz"
    real.save(path, "left", obs, cmd, {})
    with np.load(path, allow_pickle=False) as z:
        assert z["action"].shape == (4, 6) and z["sent"].shape == (4, 6)
        assert z["measured"].shape == (18, 6) and z["command_history"].shape == (18, 2, 6)
        np.testing.assert_array_equal(z["sent"], r.sent)
        assert z["follower_read_ns"][-1, 1] - z["follower_read_ns"][4, 1] >= 0.5e9
        for j, v in enumerate(real.CAMERAS):
            rgb = z[f"{v}_rgb"]
            assert rgb.shape == (18, *real.RENDER_SIZES[v], 3) and rgb.dtype == np.uint8
            np.testing.assert_array_equal(rgb[:, 0, 0, 0], (z[f"{v}_frame_id"] + j * 21) % 251)
        assert np.isnan(z["wrist_device_ms"]).all() and np.isfinite(z["external_device_ms"]).all()
        assert json.loads(z["metadata"].item())["outcome"] == "operator_success"
    with pytest.raises(FileExistsError):
        real.save(path, "left", obs, cmd, {})
    assert len(real.pending(tmp_path)) == 14


@pytest.mark.parametrize("bad", ["camera", "deadline", "start", "counter"])
def test_faults_do_not_become_success(bad):
    r = Rig()
    if bad == "camera":
        r.cameras["external"].age = 101_000_000
    if bad == "deadline":
        r.leader_read_ms = 45
    if bad == "start":
        r.robot.read = lambda: real.HOME + np.array([25, 0, 0, 0, 0, 0])
    if bad == "counter":
        cam = r.cameras["external"]

        def stuck_counter():
            return RGBFrame(np.zeros((2, 2, 3), np.uint8), r.clock(), 1)

        cam.latest = stuck_counter
    with pytest.raises((RuntimeError, ValueError)):
        r.record(limit=4)
    if bad != "counter":
        assert not r.sent


def test_preflight_and_preview_send_nothing(tmp_path, monkeypatch):
    r = Rig()
    real.preflight(r.leader, r.robot, r.cameras, clock=r.clock, sleep=r.clock.sleep)
    assert not r.sent
    unsuitable = tmp_path / "preview"
    monkeypatch.setattr(real, "follower_port", lambda: pytest.fail("should not discover devices"))
    real.main(["--output", str(unsuitable)])
    assert not unsuitable.exists()
    assert real.port_identity("/dev/tty.usbmodem5") == real.port_identity("/dev/cu.usbmodem5")


def test_check_refuses_swapped_motor_ports_before_opening_any_device(tmp_path, monkeypatch):
    monkeypatch.setattr(real, "follower_port", lambda: "/dev/cu.usbmodem5")
    monkeypatch.setattr(
        real, "wrist_source", lambda: pytest.fail("should stop before opening cameras")
    )
    with pytest.raises(ValueError, match="lab follower"):
        real.main(
            [
                "--check",
                "--leader-port",
                "/dev/tty.usbmodem5",
                "--port",
                "/dev/cu.other",
                "--output",
                str(tmp_path),
            ]
        )


def test_leader_adapter_checks_its_own_calibration_and_only_reads(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from robot import hardware

    calibration = tmp_path / "calibration"
    monkeypatch.setattr(hardware, "_sudo_calibration_dir", lambda role: calibration / role)
    arm = Mock(is_connected=True, is_calibrated=False, calibration_fpath=tmp_path / "leader.json")
    constructor = Mock(return_value=arm)
    monkeypatch.setitem(
        sys.modules,
        "lerobot.teleoperators.so_leader",
        SimpleNamespace(SO101Leader=constructor, SO101LeaderConfig=SimpleNamespace),
    )
    adapter = hardware.LeRobotLeader("/dev/leader", "my_leader")
    cfg = constructor.call_args.args[0]
    assert cfg.use_degrees and cfg.calibration_dir == calibration / "teleoperators/so_leader"
    with pytest.raises(FileNotFoundError):
        adapter.__enter__()
    assert not arm.connect.called
    arm.calibration_fpath.touch()
    with pytest.raises(RuntimeError, match="leader calibration"):
        adapter.__enter__()
    arm.connect.assert_called_once_with(calibrate=False)
    arm.disconnect.assert_called_once()
    arm.is_calibrated = True
    arm.get_action.return_value = {
        f"{k}.pos": v for k, v in zip(real.ALL_JOINTS, real.HOME, strict=True)
    }
    with adapter:
        np.testing.assert_array_equal(adapter.read(), real.HOME)
    assert (
        not arm.send_feedback.called and not arm.enable_torque.called and not arm.calibrate.called
    )


def mock_session(root, rig, monkeypatch):
    calib = root.parent / "leader.json"
    calib.write_text("{}")
    rig.leader.arm = SimpleNamespace(calibration_fpath=calib)
    monkeypatch.setattr(real, "follower_port", lambda: "/dev/mock-follower")
    monkeypatch.setattr(real, "wrist_source", lambda: "uvc:1")
    monkeypatch.setattr(
        real,
        "RGBCamera",
        lambda src, size: nullcontext(rig.cameras["wrist" if "uvc" in src else "external"]),
    )
    monkeypatch.setattr(real, "LeRobotLeader", lambda *a: nullcontext(rig.leader))
    monkeypatch.setattr(real, "LeRobotSO101", lambda *a, **kw: nullcontext(rig.robot))
    return SimpleNamespace(
        output=root,
        execute=True,
        check=False,
        side=None,
        port=None,
        leader_port="/dev/mock-leader",
        wrist=None,
        external=real.DEFAULT_EXTERNAL,
        leader_id="my_leader",
        robot_id="my_follower",
    )


def test_one_attempt_per_invocation_quota_and_resume(tmp_path, monkeypatch):
    root = tmp_path / "accepted"
    rig = Rig()
    take = rig.record(limit=3)
    rig.leader.read = lambda: real.HOME.copy()
    args = mock_session(root, rig, monkeypatch)
    monkeypatch.setattr(real, "preflight", lambda *a: None)
    homes = []
    monkeypatch.setattr(real, "home_robot", lambda *a, **kw: homes.append(kw["execute"]))
    monkeypatch.setattr(real, "capture", lambda *a: take)

    def attempt(result):
        keys = iter(["", "", result])
        monkeypatch.setattr("builtins.input", lambda _: next(keys))  # A fourth prompt is a failure.
        before = len(homes)
        real.run(args)
        assert next(keys, None) is None and len(homes) == before + 1

    for discard in ("r", "q"):
        attempt(discard)
        assert not list(root.glob("*.npz"))
    attempt("")
    assert {p.name for p in root.iterdir()} == {"left-01.npz"}
    assert Counter(s for s, p in real.pending(root)) == {"left": 4, "right": 5, "far": 5}
    first = (root / "left-01.npz").stat().st_ino
    args.side = "far"
    for i in range(1, 6):
        attempt("")
        assert (root / f"far-{i:02}.npz").exists()
    with monkeypatch.context() as m:
        m.setattr(real, "follower_port", lambda: pytest.fail("side quota already complete"))
        real.run(args)
    args.side = None
    for _ in range(9):
        attempt("")
    assert not real.pending(root) and (root / "left-01.npz").stat().st_ino == first
    assert Counter(p.stem.split("-")[0] for p in root.glob("*.npz")) == real.QUOTAS
    monkeypatch.setattr(real, "follower_port", lambda: pytest.fail("quota already complete"))
    real.run(args)


def test_saved_single_take_excludes_setup_and_does_not_return_afterwards(tmp_path, monkeypatch):
    root = tmp_path / "takes"
    r = TrackingRig(real.HOME + [65, 0, 0, 0, 65, 0])
    args = mock_session(root, r, monkeypatch)
    original_check, original_guide = real.preflight, real.guide_return
    original_home, original_capture = real.home_robot, real.capture
    timing = {"clock": r.clock, "sleep": r.clock.sleep}
    counts = Counter()
    recording = []

    def check(*args):
        counts["check"] += 1
        original_check(*args, **timing)

    def guide(leader, robot, cameras, stop):
        counts["guide"] += 1
        r.steer([0, 4], -80)
        # First pause well outside 45°; a second Enter must resume, not terminate or auto-home.
        original_guide(leader, robot, cameras, lambda: counts["guide"] == 1, **timing)

    def home(robot, control, *, execute, check_ready, wrist_roll_deg):
        assert wrist_roll_deg == -90
        assert execute and real.home_error(r.q) <= real.HOME_MAX_TRAVEL_DEG
        if not counts["home drift"]:
            # Follower drifted out after Enter, before the real homing guard reads it.
            counts["home drift"] += 1
            r.q[[0, 4]] += 2
        return original_home(robot, control, execute=True, wrist_roll_deg=wrist_roll_deg, **timing)

    def capture(leader, robot, cameras, stop):
        r.steer(0, 70)
        before = len(r.sent)
        obs, commands = original_capture(leader, robot, cameras, lambda: False, limit=50, **timing)
        assert real.home_error(r.q) > real.HOME_MAX_TRAVEL_DEG  # Needs manual return next time.
        recording.append((r.sent[before:], [c["send_ns"] for c in commands]))
        return obs, commands

    def keyboard(prompt):
        assert not counts["rated"], "no prompt or motion after rating a take"
        if "saves SUCCESS" in prompt:
            counts["rated"] += 1
        return ""

    monkeypatch.setattr(real, "preflight", check)
    monkeypatch.setattr(real, "guide_return", guide)
    monkeypatch.setattr(real, "home_robot", home)
    monkeypatch.setattr(real, "capture", capture)
    monkeypatch.setattr("builtins.input", keyboard)
    real.run(args)

    assert counts == {"check": 1, "guide": 3, "home drift": 1, "rated": 1}
    assert len(real.pending(root)) == 14 and real.home_error(r.q) > real.HOME_MAX_TRAVEL_DEG
    [(targets, stamps)] = recording
    assert len(r.sent) > len(targets)
    np.testing.assert_array_equal(r.sent[-len(targets) :], targets)
    with np.load(root / "left-01.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["sent"], targets)
        np.testing.assert_array_equal(z["send_ns"], stamps)
        np.testing.assert_allclose(z["measured"][0], real.HOME, atol=1e-6)
        assert len(z["wrist_rgb"]) == len(z["external_rgb"]) == 50 + real.TAIL
        assert z["scheduled_ns"][0] <= stamps[0][0] < z["scheduled_ns"][0] + real.PERIOD


@pytest.mark.parametrize("check_only", [False, True])
def test_reported_start_pose_stops_before_prompt_or_motion(tmp_path, monkeypatch, check_only):
    start = real.HOME.copy()
    start[2] = 97.02
    r = TrackingRig(start)
    args = mock_session(tmp_path / "takes", r, monkeypatch)
    args.execute, args.check = not check_only, check_only
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("must not offer motion"))
    with pytest.raises(ValueError, match=r"elbow_flex=97\.020°.*\[-96\.8, 96\.8\]°.*home 38°"):
        real.run(args)
    assert not r.sent and not list(args.output.glob("*.npz"))
    if check_only:
        assert not args.output.exists()


def test_empty_first_tick_exits_without_restarting_or_filling_a_slot(tmp_path, monkeypatch):
    r = TrackingRig(real.HOME)
    args = mock_session(tmp_path / "takes", r, monkeypatch)
    keys = iter(["", ""])
    monkeypatch.setattr("builtins.input", lambda _: next(keys))
    monkeypatch.setattr(real, "home_robot", lambda *a, **kw: None)
    monkeypatch.setattr(real, "preflight", lambda *a: None)
    monkeypatch.setattr(real, "enter_pressed", lambda: True)
    real.run(args)
    assert not r.sent and not list(args.output.glob("*.npz"))
