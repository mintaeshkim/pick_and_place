import json
import subprocess
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch

import deploy
import robot.cameras as camera_tools
from config import CONTROLLED_PLACEMENT, SO101_GOAL_SPEC, RLPDConfig
from deploy import _frames, run_episode
from eval import make_eval_env
from rl.policy import ExternalMaskActor, GoalMaskActor, VisionActor, VisionJointPolicy
from robot import hardware
from robot.cameras import RGBCamera, RGBFrame
from robot.control import HOME_POSE, JointTarget
from robot.hardware import home_robot
from task.env import ARCHIVED_TASK, SO101_CONTROL, SO101_TASK, FrameEnv, VisualFrameEnv
from task.observations import (
    CAMERAS,
    DEPTH_CONFIG,
    MASK_CONFIG,
    PROPRIO_DIM,
    RGB_SHAPE,
    VisionObservation,
)


@pytest.mark.parametrize(
    ("version", "linked"), [(1, False), (2, False), (3, False), (4, False), (1, True)]
)
def test_visual_export_matches_native_rgb_actor_and_excludes_privileged_state(
    tmp_path, version, linked
):
    external_depth, goal_mask = version == 2, version in (3, 4)
    config = RLPDConfig(hidden_dims=(16, 16), num_critics=2)
    control = replace(SO101_CONTROL, link_wrist_to_pan=linked)
    actor = (
        (GoalMaskActor if version == 3 else ExternalMaskActor)(control.action_dim, config)
        if goal_mask
        else VisionActor(control.action_dim, config, external_depth=external_depth)
    ).eval()
    with torch.no_grad():
        if external_depth:
            actor.depth_kernel.fill_(0.125)
        if version == 4:
            actor.mask_kernel.fill_(0.125)
    task = replace(SO101_TASK, placement_rule=CONTROLLED_PLACEMENT) if goal_mask else SO101_TASK
    if linked:
        task = replace(task, home_wrist_roll_deg=-90, placement_rule=CONTROLLED_PLACEMENT)
    with VisualFrameEnv(
        task=task, control=control, external_depth=external_depth, goal_mask=goal_mask
    ) as env:
        # Compare both actors on the very same captured frames, not a second MSAA render.
        env.encode_actor = Mock(wraps=env.encode_actor)
        observation, _ = env.reset(seed=42)
        frames, _, _ = env.encode_actor.call_args.args
        if goal_mask:
            frames = {
                **frames,
                "goal_mask": env.world.external_goal_mask(env.render_sizes["external"]),
            }
        metadata = {
            "algorithm": "direct visual GC-RLPD" if version == 3 else "asymmetric visual GC-RLPD",
            "goal_mask": MASK_CONFIG if goal_mask else None,
            "scene": "vision",
            "agent_config": asdict(config),
            "goal_spec": asdict(env.goal_spec),
            "task_config": asdict(env.task),
            "control_config": asdict(env.control_config),
            "action_mode": env.control_config.joint_action_mode,
            "camera_geometry": env.camera_geometry,
            "render_config": env.render_config,
            "camera_order": list(CAMERAS),
            "rgb_shape": list(RGB_SHAPE),
            "proprio_dim": PROPRIO_DIM,
            "external_depth": DEPTH_CONFIG if external_depth else None,
        }
        if goal_mask:
            metadata["placement_protocol"] = {"timeout_terminal": False}
        (tmp_path / "run_config.json").write_text(json.dumps(metadata))
        checkpoint = tmp_path / "checkpoint.pt"
        torch.save(
            {
                "schema_version": 1,
                "stage": "online",
                "agent_type": "RLPDAgent",
                "step": 80000,
                "agent_config": asdict(config),
                "agent": {"actor": actor.state_dict(), "critic": {"privileged": torch.ones(1)}},
                "replay": {"state": np.ones((10, 40))},
            },
            checkpoint,
        )
        output = tmp_path / "actor.pt"
        VisionJointPolicy.from_checkpoint(checkpoint).save(output)
        exported = torch.load(output, weights_only=False)
        assert exported["schema_version"] == version
        assert not {"critic", "replay", "normalizer", "teacher"} & exported.keys()
        assert exported["training_step"] == 80000
        assert exported["render_config"] == env.render_config
        policy = VisionJointPolicy.load(output)
        if goal_mask:
            with pytest.raises(ValueError, match="goal mask"):
                policy.action_observation(
                    {k: v for k, v in observation["actor"].items() if k != "goal_mask"}
                )
            assert policy.metadata["placement_protocol"] == metadata["placement_protocol"]
            with make_eval_env(policy) as evaluation:
                assert not evaluation.timeout_terminal
            # Historical exported actors lacked the timeout tag.
            old = SimpleNamespace(
                metadata={k: v for k, v in policy.metadata.items() if k != "placement_protocol"},
                control=policy.control,
                external_depth=False,
                goal_mask=True,
            )
            with make_eval_env(old) as evaluation:
                assert evaluation.timeout_terminal
        assert not policy.actor.training
        assert not any(value.requires_grad for value in policy.actor.parameters())
        inputs = observation["actor"]
        with torch.inference_mode():
            expected = actor.deterministic(
                torch.from_numpy(inputs["proprio"]).unsqueeze(0),
                torch.from_numpy(inputs["rgb"]).unsqueeze(0),
                torch.from_numpy(inputs["goal_mask" if goal_mask else "depth"]).unsqueeze(0)
                if goal_mask or external_depth
                else None,
            )[0].numpy()
        np.testing.assert_allclose(
            policy.action(frames, env.world.joint_state(), env.encoder.command_history),
            expected,
            atol=1e-7,
        )
        np.testing.assert_allclose(policy.action_observation(inputs), expected, atol=1e-7)
        with pytest.raises(ValueError, match="frame size"):
            policy.action(
                {**frames, "wrist": frames["wrist"][:100]},
                env.world.joint_state(),
                env.encoder.command_history,
            )
        with pytest.raises(FileExistsError):
            policy.save(output)
        exported["camera_order"] = list(reversed(CAMERAS))
        with pytest.raises(ValueError, match="order"):
            VisionJointPolicy(exported)
        exported["camera_order"] = list(CAMERAS)
        exported["control_config"]["fps"] = 30
        with pytest.raises(ValueError, match="25 Hz"):
            VisionJointPolicy(exported)


class Clock:
    def __init__(self):
        self.now = 1_000_000_000

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += round(seconds * 1e9)


class Camera:
    def __init__(self, clock, age_ms=0):
        self.clock, self.age_ms = clock, age_ms
        self.rgb = np.full((360, 640, 3), 90, np.uint8)

    def latest(self):
        # A callback can finish after snapshot acquisition has begun.
        self.clock.now += 10
        return RGBFrame(self.rgb, self.clock() - round(self.age_ms * 1e6), self.clock.now)


class Robot:
    def __init__(self, clock, failure=None):
        self.clock, self.failure = clock, failure
        self.measured = np.array([0, -43, 38, 55, 0, 30], dtype=float)
        self.sent = []

    def read(self):
        self.clock.sleep(0.002)
        return self.measured.copy()

    def send(self, target):
        self.clock.sleep(0.001)
        if self.failure:
            raise self.failure
        self.sent.append(target.copy())
        return target


class Policy:
    control = SO101_CONTROL

    def __init__(self, clock, inference_ms=3):
        self.metadata = {"goal_spec": asdict(SO101_GOAL_SPEC), "task_config": asdict(ARCHIVED_TASK)}
        self.clock, self.inference_ms = clock, inference_ms
        self.histories = []

    def action(self, frames, measured, history):
        self.histories.append(history)
        self.clock.sleep(self.inference_ms / 1000)
        return np.array([0.5, -0.5, 0.5, -0.5, 1, 0.3], np.float32)


@pytest.mark.parametrize(
    "pose",
    [
        [-2.6, -42.9, 60, 34.1, -10.3, 70.6],
        [-27.4, -33.6, 54.6, 73.6, -35.6, 49.8],
    ],
)
def test_home_reaches_sim_reset_with_bounded_arm_and_gripper_motion(pose):
    clock, robot = Clock(), Mock()
    targets, times = [], []
    held = np.array(pose)
    with FrameEnv() as env:
        env.world.reset(np.array([0.23, 0.09, 0.015]), np.array([0.24, 0, 0.015]), held)

        def read():
            env.world.apply(JointTarget(held[:5], held[5]))
            return env.world.joint_state()

        def send(target):
            held[:] = target
            targets.append(target.copy())
            times.append(clock())
            return held

        robot.read, robot.send = read, send
        report = home_robot(robot, env.control_config, execute=True, clock=clock, sleep=clock.sleep)

    assert report["status"] == "completed" and report["commands_sent"] == len(targets)
    np.testing.assert_array_equal(targets[0], report["initial_measured"])
    np.testing.assert_allclose(targets[-1], HOME_POSE, atol=1e-10)
    assert np.all(np.abs(np.array(report["final_measured"]) - HOME_POSE) <= (3, 3, 3, 3, 3, 5))
    assert np.all(np.diff(times) >= 40_000_000)
    velocity = np.diff(targets, axis=0) * 25
    acceleration = np.diff(np.vstack([np.zeros(6), velocity, np.zeros(6)]), axis=0) * 25
    assert np.all(np.abs(velocity) <= np.array([15] * 5 + [20]) + 1e-8)
    assert np.all(np.abs(acceleration) <= np.array([30] * 5 + [40]) + 1e-8)


@pytest.mark.parametrize("execute", [False, True])
def test_home_before_policy_uses_measured_pose_and_never_moves_in_preview(tmp_path, execute):
    clock = Clock()
    robot, policy = Robot(clock), Policy(clock)
    robot.measured[2] += 15
    original = robot.measured.copy()
    policy_inputs = []
    driver_send, actor_action = robot.send, policy.action

    def send(target):
        sent = driver_send(target)
        robot.measured = sent + 0.25  # Feedback and acknowledged targets are distinct.
        return sent

    def action(frames, measured, history):
        policy_inputs.append((measured.copy(), history.copy()))
        return actor_action(frames, measured, history)

    robot.send, policy.action = send, action
    report = run_episode(
        policy,
        robot,
        {v: Camera(clock) for v in CAMERAS},
        tmp_path / "run",
        home=True,
        execute=execute,
        steps=1,
        clock=clock,
        sleep=clock.sleep,
    )
    phase = report["homing"]
    expected = np.array(HOME_POSE) + 0.25 if execute else original
    assert phase["status"] == ("completed" if execute else "preview")
    for measured, history in policy_inputs:
        np.testing.assert_allclose(measured, expected)
        np.testing.assert_allclose(history, np.tile(expected, (2, 1)))
    assert report["policy_commands_sent"] == int(execute)
    assert len(robot.sent) == report["commands_sent"] == phase["commands_sent"] + int(execute)
    if not execute:
        assert not robot.sent


@pytest.mark.parametrize(
    "fault",
    [
        "far",
        "invalid",
        "moving",
        "stuck",
        "timeout",
        "camera",
        "camera_midway",
        "late",
        "interrupt",
    ],
)
def test_homing_fault_never_starts_policy(tmp_path, fault):
    clock = Clock()
    robot, policy = Robot(clock), Policy(clock)
    # A frozen joint 6° off home is inside the tracking guard but outside the settle tolerance.
    robot.measured[2] += {"far": 46, "invalid": float("nan"), "stuck": 20}.get(fault, 6)

    cameras = {v: Camera(clock, age_ms=101 if fault == "camera" else 0) for v in CAMERAS}

    def read():
        if fault == "late":
            clock.sleep(0.05)
        if fault == "moving":
            robot.measured[0] += 2
        if fault == "camera_midway" and len(robot.sent) == 3:
            cameras["wrist"].age_ms = 101
        return robot.measured.copy()

    robot.read = read
    if fault == "interrupt":
        robot.failure = KeyboardInterrupt()
    with pytest.raises((ValueError, RuntimeError, KeyboardInterrupt)):
        run_episode(
            policy,
            robot,
            cameras,
            tmp_path / "run",
            home=True,
            execute=True,
            steps=1,
            clock=clock,
            sleep=clock.sleep,
        )
    result = json.loads((tmp_path / "run/session.json").read_text())
    assert (
        result["status"]
        == result["homing"]["status"]
        == ("interrupted" if fault == "interrupt" else "failed")
    )
    assert len(robot.sent) == result["homing"]["commands_sent"] == result["commands_sent"]
    assert result["policy_commands_sent"] == result["completed_steps"] == 0
    assert not policy.histories
    if fault == "camera_midway":
        assert len(robot.sent) == 3
    elif fault not in ("stuck", "timeout"):
        assert not robot.sent
    if fault == "stuck":
        assert "not following" in result["error"]
    if fault == "timeout":
        assert "timed out" in result["error"]


@pytest.mark.parametrize("execute", [False, True])
def test_home_only_cli_needs_no_cameras_or_policy(tmp_path, monkeypatch, execute):
    clock = Clock()
    robot = Robot(clock)
    if not execute:
        robot.measured[2] += 10
    monkeypatch.setattr(deploy, "LeRobotSO101", lambda *a, **kw: nullcontext(robot))
    monkeypatch.setattr(
        deploy, "home_robot", lambda *a, **kw: home_robot(*a, **kw, clock=clock, sleep=clock.sleep)
    )
    monkeypatch.setattr(deploy.VisionJointPolicy, "load", lambda *a: pytest.fail("loaded a policy"))
    monkeypatch.setattr(deploy, "RGBCamera", lambda *a, **kw: pytest.fail("opened a camera"))
    out = tmp_path / "home"
    args = ["--home-only", "--port", "test", "--robot-id", "test", "--output", str(out)]
    deploy.main(args + (["--execute"] if execute else []))
    report = json.loads((out / "homing.json").read_text())
    assert report["status"] == ("completed" if execute else "preview")
    assert report["target"] == list(HOME_POSE)
    assert report["commands_sent"] == len(robot.sent) and bool(robot.sent) == execute


def test_lab_devices_follow_identity_not_enumeration_order(monkeypatch):
    wrist = camera_tools.WRIST_MODEL
    for names, index in [({0: wrist, 1: "RealSense"}, 0), ({1: "RealSense", 2: wrist}, 2)]:
        monkeypatch.setattr(camera_tools, "mac_usb_cameras", Mock(return_value=names))
        assert camera_tools.wrist_source() == f"uvc:{index}"
    for names in [{0: "RealSense"}, {0: wrist, 2: wrist}]:
        monkeypatch.setattr(camera_tools, "mac_usb_cameras", Mock(return_value=names))
        with pytest.raises(RuntimeError, match="Expected one"):
            camera_tools.wrist_source()

    def usb(port, serial):
        return SimpleNamespace(device=port, vid=0x1A86, pid=0x55D3, serial_number=serial)

    arm = usb("/dev/cu.usbmodemA", "5B61032948")
    other = usb("/dev/cu.usbmodemB", "OTHER")
    assert hardware.follower_port([other, arm]) == arm.device
    for devices in [[other], [arm, usb("/dev/cu.usbmodemC", arm.serial_number)]]:
        with pytest.raises(RuntimeError, match="Expected one"):
            hardware.follower_port(devices)


def test_mac_camera_list_hides_internal_without_renumbering_usb(monkeypatch, capsys):
    monkeypatch.setattr(camera_tools.sys, "platform", "darwin")
    usb = int.from_bytes(b"usb ", "big")
    external = "AVCaptureDeviceTypeExternal"
    devices = [
        ["MacBook Camera", "AVCaptureDeviceTypeBuiltInWideAngleCamera", usb],
        ["Intel RealSense 435i", external, usb],
        ["FaceTime HD Camera", external, usb],
        [camera_tools.WRIST_MODEL, external, usb],
        ["Virtual Camera", external, 0],
    ]
    lookup = Mock(return_value=SimpleNamespace(stdout=json.dumps(devices)))
    monkeypatch.setattr(camera_tools.subprocess, "run", lookup)
    monkeypatch.setattr(camera_tools.cv2, "VideoCapture", lambda *a: pytest.fail("opened camera"))
    assert camera_tools.mac_usb_cameras() == {1: devices[1][0], 3: camera_tools.WRIST_MODEL}
    assert camera_tools.wrist_source() == "uvc:3"
    deploy.main(["devices"])
    output = capsys.readouterr().out
    assert "uvc:1  Intel RealSense" in output and f"uvc:3  {camera_tools.WRIST_MODEL}" in output
    assert "realsense:231522073036" in output
    assert all(name not in output for name in ("MacBook", "FaceTime", "Virtual", "uvc:0", "uvc:2"))
    assert lookup.call_args.args[0][0] == "/usr/bin/osascript"
    for index in ("0", "2", "4", "99", "-1"):
        with (
            pytest.raises(ValueError, match="not an external USB camera"),
            RGBCamera(f"uvc:{index}", (360, 640)),
        ):
            pytest.fail("opened non-USB camera")


@pytest.mark.parametrize(
    "cause,detail",
    [
        (subprocess.TimeoutExpired("osascript", 10), "timed out"),
        (subprocess.CalledProcessError(1, "osascript", stderr="lookup denied"), "lookup denied"),
    ],
)
def test_mac_camera_lookup_reports_cause_and_never_guesses(monkeypatch, cause, detail):
    monkeypatch.setattr(camera_tools.sys, "platform", "darwin")
    monkeypatch.setattr(camera_tools.subprocess, "run", Mock(side_effect=cause))
    monkeypatch.setattr(camera_tools.cv2, "VideoCapture", lambda *a: pytest.fail("opened camera"))
    with pytest.raises(RuntimeError, match=detail):
        camera_tools.wrist_source()
    with pytest.raises(RuntimeError, match=detail), RGBCamera("uvc:1", (360, 640)):
        pytest.fail("opened camera")


def test_sudo_uses_users_calibration_and_creates_only_fresh_log_dirs(tmp_path, monkeypatch):
    for key in ("HF_LEROBOT_CALIBRATION", "HF_LEROBOT_HOME", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(key, raising=False)
    user = SimpleNamespace(pw_dir=str(tmp_path), pw_uid=501, pw_gid=20)
    monkeypatch.setattr(hardware, "sudo_user", lambda: user)
    assert (
        hardware._sudo_calibration_dir()
        == tmp_path / ".cache/huggingface/lerobot/calibration/robots/so_follower"
    )
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", "/chosen")
    assert hardware._sudo_calibration_dir() is None  # LeRobot handles the explicit override.
    mkdir = Mock()
    monkeypatch.setattr(deploy, "sudo_user", lambda: user)
    monkeypatch.setattr(deploy.subprocess, "run", mkdir)
    deploy._new_log_dir(tmp_path / "run")
    assert [c.args[0] for c in mkdir.call_args_list] == [
        ["/bin/mkdir", "-p", str(tmp_path)],
        ["/bin/mkdir", str(tmp_path / "run")],
    ]
    assert all(c.kwargs["user"] == 501 and c.kwargs["group"] == 20 for c in mkdir.call_args_list)


def test_driver_refuses_mismatched_motor_calibration(tmp_path):
    adapter = hardware.LeRobotSO101.__new__(hardware.LeRobotSO101)
    adapter.robot = Mock(
        calibration_fpath=tmp_path / "my_follower.json", is_calibrated=False, is_connected=True
    )
    with pytest.raises(FileNotFoundError):
        adapter.connect()
    adapter.robot.connect.assert_not_called()
    adapter.robot.calibration_fpath.touch()
    with pytest.raises(RuntimeError, match="does not match"):
        adapter.connect()
    adapter.robot.connect.assert_called_once_with(calibrate=False)
    adapter.robot.disconnect.assert_called_once()


def test_sudo_driver_metadata_saves_the_resolved_path_as_json(tmp_path, monkeypatch):
    @dataclass
    class Config:
        calibration_dir: Path

    calibration = tmp_path / "my_follower.json"
    calibration.write_text("{}")
    adapter = hardware.LeRobotSO101.__new__(hardware.LeRobotSO101)
    adapter.robot = SimpleNamespace(config=Config(tmp_path), calibration_fpath=calibration)
    monkeypatch.setattr(hardware, "version", lambda _: "test")
    saved = json.loads(json.dumps(adapter.metadata()))
    assert saved["driver_config"]["calibration_dir"] == str(tmp_path)


@pytest.fixture
def stage_rig(tmp_path, monkeypatch):
    """Real CLI, preflight and episode loop; only the clock and devices are fake."""
    clock = Clock()
    robot, policy = Robot(clock), Policy(clock)
    policy.metadata["training_step"] = 870_000
    policy.camera_sizes = {"wrist": (360, 640), "external": (480, 640)}
    policy.external_depth = False
    robot.metadata = dict
    rates, views, first_send = {}, [], []
    rig = SimpleNamespace(pixels=lambda source, number, rgb: rgb)

    def send(target):
        if not first_send:
            first_send.append(len(policy.histories))
        robot.sent.append(target.copy())
        robot.measured = target.copy()
        return target

    robot.send = send

    class Stream:
        def __init__(self, source, size, **kwargs):
            views.append(source)
            self.hz, self.used_hz = rates.get(source, (30, 30))
            self.rgb = np.zeros((*size, 3), np.uint8)
            self.metadata = {"source": source}

        @property
        def received(self):
            return clock() * self.hz // 10**9

        def latest(self):
            n = clock() * self.used_hz // 10**9
            return RGBFrame(
                rig.pixels(self.metadata["source"], n, self.rgb), n * 10**9 // self.used_hz, n
            )

    monkeypatch.setattr(deploy, "ROOT", tmp_path)
    monkeypatch.setattr(deploy, "wrist_source", lambda: "uvc:1")
    monkeypatch.setattr(deploy, "follower_port", lambda: "test-port")
    monkeypatch.setattr(deploy, "sudo_user", lambda: None)
    shipped_load = deploy.VisionJointPolicy.load
    monkeypatch.setattr(deploy.VisionJointPolicy, "load", lambda *args: policy)
    monkeypatch.setattr(deploy, "RGBCamera", lambda *args, **kw: nullcontext(Stream(*args, **kw)))
    monkeypatch.setattr(deploy, "LeRobotSO101", lambda *args, **kw: nullcontext(robot))

    def seconds():
        return clock() / 1e9

    monkeypatch.setattr(
        deploy,
        "time",
        SimpleNamespace(
            perf_counter=seconds, monotonic=seconds, perf_counter_ns=clock, sleep=clock.sleep
        ),
    )
    monkeypatch.setattr(
        deploy,
        "run_episode",
        lambda *a, **kw: run_episode(*a, **kw, clock=clock, sleep=clock.sleep),
    )
    rig.robot, rig.rates, rig.views, rig.first_send = robot, rates, views, first_send
    rig.shipped_load = shipped_load
    return rig


@pytest.mark.parametrize(
    "args,steps", [([], 0), (["test", "--execute"], 25), (["run", "--execute"], 250)]
)
def test_automatic_stages(stage_rig, tmp_path, args, steps):
    deploy.main(args)
    [directory] = (tmp_path / "runs/hardware").iterdir()
    result = json.loads((directory / "result.json").read_text())
    dry = json.loads((directory / "check/session.json").read_text())
    assert result["status"] == "completed" and result["port"] == "test-port"
    assert result["policy"] == str(deploy.DEFAULT_POLICY)
    assert stage_rig.views == ["uvc:1", deploy.DEFAULT_EXTERNAL]
    assert dry["completed_steps"] == 125 and dry["commands_sent"] == 0
    assert all(29 <= f["received_hz"] <= 31 for f in result["preflight"]["frames"].values())
    if steps:
        motion = json.loads((directory / "motion/session.json").read_text())
        assert stage_rig.first_send == [
            126
        ]  # Dry warm-up and all 125 ticks before any home target.
        assert motion["homing"]["status"] == "completed"
        assert motion["policy_commands_sent"] == motion["completed_steps"] == steps
        assert len(stage_rig.robot.sent) == motion["commands_sent"]
        tracking = result["episode"]["tracking_next_read"]
        assert tracking["pairs"] == steps - 1
        assert tracking["arm_max_deg"] == tracking["gripper_mae_opening_units"] == 0
    else:
        assert not stage_rig.robot.sent and not (directory / "motion").exists()
    assert not list(directory.rglob("diagnose.mp4")) and not list(directory.rglob("frames.npz"))


@pytest.mark.parametrize("stage", ["run", "diagnose"])
@pytest.mark.parametrize("rates", [(20, 20), (30, 15)])
def test_unhealthy_stream_never_arms(stage_rig, tmp_path, rates, stage):
    stage_rig.rates["uvc:1"] = rates
    out = tmp_path / "bad-wrist"
    with pytest.raises(RuntimeError, match="Preflight failed: wrist"):
        deploy.main([stage, "--execute", "--output", str(out)])
    result = json.loads((out / "result.json").read_text())
    assert result["status"] == "failed" and result["phase"] == "preflight"
    assert not stage_rig.robot.sent and not (out / "motion").exists()
    if stage == "diagnose":
        assert result["diagnostic_frames"] == 0
    with pytest.raises(SystemExit):
        deploy.main(["check", "--output", str(out)])


def test_shipped_870k_through_preflight_and_test_without_hardware(stage_rig, tmp_path, monkeypatch):
    monkeypatch.setattr(deploy.VisionJointPolicy, "load", stage_rig.shipped_load)
    out = tmp_path / "shipped-actor"
    deploy.main(["test", "--execute", "--output", str(out)])
    motion = json.loads((out / "motion/session.json").read_text())
    assert motion["policy"]["training_step"] == 870_000
    assert motion["status"] == "completed" and motion["policy_commands_sent"] == 25
    assert len(stage_rig.robot.sent) == motion["commands_sent"]


def test_diagnose_records_the_shipped_650k_actors_exact_ticks_after_disconnect(
    stage_rig, tmp_path, monkeypatch
):
    path = (
        Path(__file__).resolve().parents[1]
        / "data/deployment/visual_actor_650000_placement95pct.pt"
    )
    actor = stage_rig.shipped_load(path)
    action, save = actor.action, deploy.save_diagnosis
    seen, disconnected = [], []

    def pixels(source, number, rgb):
        # Encode identity and frame ID in each native image; external crop excludes its top band.
        image = np.empty_like(rgb)
        image[:] = (200, number % 64, 0) if source.startswith("uvc:") else (0, number % 64, 200)
        if not source.startswith("uvc:"):
            image[:60] = 255
        return image

    def observe(frames, measured, history):
        seen.append([frames[view][120, 0].tolist() for view in CAMERAS])
        return action(frames, measured, history)

    @contextmanager
    def follower(*args, **kwargs):
        try:
            yield stage_rig.robot
        finally:
            disconnected.append(True)

    def export(output, samples):
        assert disconnected and len(samples) == 50
        save(output, samples)

    stage_rig.pixels = pixels
    stage_rig.rates["uvc:1"] = (30, 24)  # A few ticks reuse a still-fresh wrist frame.
    monkeypatch.setattr(actor, "action", observe)
    monkeypatch.setattr(deploy.VisionJointPolicy, "load", lambda *a: actor)
    monkeypatch.setattr(deploy, "LeRobotSO101", follower)
    monkeypatch.setattr(deploy, "save_diagnosis", export)
    out = tmp_path / "grasp"
    deploy.main(["diagnose", "--policy", str(path), "--execute", "--output", str(out)])
    result = json.loads((out / "result.json").read_text())
    motion = out / "motion"
    session = json.loads((motion / "session.json").read_text())
    rows = [json.loads(line) for line in (motion / "steps.jsonl").read_text().splitlines()]
    assert result["status"] == session["status"] == "completed"
    assert result["preflight"]["commands_sent"] == 0 and session["homing"]["status"] == "completed"
    assert session["policy"]["training_step"] == 650_000 and session["send_hz"] == pytest.approx(25)
    assert result["diagnostic_frames"] == session["policy_commands_sent"] == len(rows) == 50
    assert len(seen) == 1 + 125 + 1 + 50  # Two warmups; no extra inference for the recording.
    assert not (out / "check/frames.npz").exists()
    assert len({r["frames"]["wrist"]["number"] for r in rows}) < len(rows)
    with np.load(motion / "frames.npz") as frames:
        np.testing.assert_array_equal(frames["step"], [r["diagnostic_frame"] for r in rows])
        np.testing.assert_array_equal(frames["step"], np.arange(50))
        native = {view: frames[view] for view in CAMERAS}
        for index, view in enumerate(CAMERAS):
            rgb = native[view]
            assert rgb.shape == (50, 360 if view == "wrist" else 480, 640, 3)
            np.testing.assert_array_equal(rgb[:, 120, 0], np.asarray(seen[-50:])[:, index])
            assert list(rgb[:, 120, 0, 1]) == [r["frames"][view]["number"] % 64 for r in rows]
        for i in (0, 24, 49):
            row = rows[i]
            replay = action(
                {v: native[v][i] for v in CAMERAS}, row["measured"], row["command_history"]
            )
            np.testing.assert_allclose(replay, row["action"], atol=1e-7, rtol=0)
    np.testing.assert_allclose([r["measured"] for r in rows[1:]], [r["sent"] for r in rows[:-1]])
    video = cv2.VideoCapture(str(motion / "diagnose.mp4"))
    try:
        assert video.get(cv2.CAP_PROP_FPS) == pytest.approx(25)
        for _ in rows:
            ok, image = video.read()
            assert ok and image.shape == (416, 960, 3)
            assert image[40, 10, 2] > 170 and image[40, 490, 0] > 170  # wrist red; external blue
            assert image[40, 490, 2] < 25  # White top band is outside the actor's external crop.
        assert not video.read()[0]
    finally:
        video.release()


@pytest.mark.parametrize("interrupt,codec_failure", [(True, False), (True, True), (False, True)])
def test_diagnose_preserves_abort_and_native_frames_without_retry(
    stage_rig, tmp_path, monkeypatch, interrupt, codec_failure
):
    send = stage_rig.robot.send
    attempts = []

    def stop_on_fourth(target):
        if target[-1] > 60:  # Fake policy sends 65; homing only sends 30.
            attempts.append(1)
            if interrupt and len(attempts) == 4:
                raise KeyboardInterrupt()
        return send(target)

    stage_rig.robot.send = stop_on_fourth
    if codec_failure:
        monkeypatch.setattr(cv2, "VideoWriter", lambda *a: Mock(isOpened=lambda: False))
    out = tmp_path / "partial"
    with pytest.raises(KeyboardInterrupt if interrupt else OSError):
        deploy.main(["diagnose", "--execute", "--output", str(out)])
    result = json.loads((out / "result.json").read_text())
    motion = out / "motion"
    rows = [json.loads(line) for line in (motion / "steps.jsonl").read_text().splitlines()]
    expected = 4 if interrupt else 50
    assert len(attempts) == len(rows) == result["diagnostic_frames"] == expected
    with np.load(motion / "frames.npz") as archive:
        np.testing.assert_array_equal(archive["step"], np.arange(expected))
    assert (motion / "diagnose.mp4").exists() != codec_failure
    assert ("diagnostic_error" in result) == codec_failure
    if interrupt:
        assert result["status"] == "interrupted" and result["phase"] == "episode"
        assert "KeyboardInterrupt" in result["error"] and "sent" not in rows[-1]
        assert sum("sent" in row for row in rows) == 3
    else:
        assert result["phase"] == "diagnostic export" and result["status"] == "failed"
        assert result["episode"]["status"] == "completed"


def test_hotplug_during_discovery_aborts_before_robot(stage_rig, tmp_path, monkeypatch):
    monkeypatch.setattr(deploy, "wrist_source", Mock(side_effect=["uvc:1", "uvc:0"]))
    monkeypatch.setattr(deploy, "LeRobotSO101", lambda *a, **kw: pytest.fail("connected robot"))
    out = tmp_path / "changed"
    with pytest.raises(RuntimeError, match="ID changed"):
        deploy.main(["test", "--execute", "--output", str(out)])
    assert json.loads((out / "result.json").read_text())["phase"] == "camera startup"


@pytest.mark.parametrize(
    "flags",
    [
        ["test"],
        ["diagnose"],
        ["run"],
        ["check", "--execute"],
        ["devices", "--execute"],
        ["run", "--execute", "--steps", "251"],
        ["diagnose", "--execute", "--steps", "51"],
        ["diagnose", "--execute", "--max-frame-age-ms", "101"],
        ["test", "--execute", "--max-frame-age-ms", "150"],
    ],
)
def test_invalid_stage_never_opens_hardware(flags, monkeypatch):
    monkeypatch.setattr(deploy, "wrist_source", lambda: pytest.fail("resolved wrist"))
    with pytest.raises(SystemExit):
        deploy.main(flags)


def test_runner_matches_sim_commands_history_limits_and_25_hz(tmp_path):
    clock = Clock()
    robot = Robot(clock)
    actions = np.random.default_rng(42).uniform(-1, 1, (60, 6)).astype(np.float32)
    cameras = {view: Camera(clock) for view in CAMERAS}
    with FrameEnv() as env:
        env.reset(seed=42)
        start = env.world.joint_state()[:5]

        class MatchingPolicy(Policy):
            def action(self, frames, measured, history):
                np.testing.assert_array_equal(history, env.encoder.command_history)
                expected = VisionObservation(self.control)(
                    frames, env.world.joint_state(), env.encoder.command_history
                )
                actual = VisionObservation(self.control)(frames, measured, history)
                np.testing.assert_array_equal(actual["proprio"], expected["proprio"])
                self.clock.sleep(0.003)
                return actions[len(robot.sent)]

        def read():
            clock.sleep(0.002)
            return env.world.joint_state()

        def send(target):
            clock.sleep(0.001)
            _, _, _, _, info = env.step(actions[len(robot.sent)])
            np.testing.assert_array_equal(
                target, np.r_[info["joint_target_deg"], info["gripper_target"]]
            )
            robot.sent.append(target.copy())
            return target

        robot.read, robot.send = read, send
        report = run_episode(
            MatchingPolicy(clock),
            robot,
            cameras,
            tmp_path / "run",
            execute=True,
            steps=len(actions),
            clock=clock,
            sleep=clock.sleep,
        )
    assert report["completed_steps"] == report["commands_sent"] == 60
    assert report["send_hz"] == pytest.approx(25)
    velocity = np.diff(np.vstack((start, np.array(robot.sent)[:, :5])), axis=0) * 25
    acceleration = np.diff(velocity, axis=0, prepend=np.zeros((1, 5))) * 25
    assert np.all(np.abs(velocity) <= np.asarray(SO101_CONTROL.max_velocity_deg_s) + 1e-8)
    assert np.all(np.abs(acceleration) <= np.asarray(SO101_CONTROL.max_acceleration_deg_s2) + 1e-8)
    assert report["software_command_delay_steps"] == 0


def test_read_only_does_not_advance_issued_command_history(tmp_path):
    clock = Clock()
    robot, policy = Robot(clock), Policy(clock)
    report = run_episode(
        policy,
        robot,
        {view: Camera(clock) for view in CAMERAS},
        tmp_path / "run",
        steps=3,
        clock=clock,
        sleep=clock.sleep,
    )
    assert report["commands_sent"] == 0 and not robot.sent
    assert report["read_hz"] == pytest.approx(25)
    for history in policy.histories:
        np.testing.assert_array_equal(history, np.tile(robot.measured, (2, 1)))


@pytest.mark.parametrize(
    "failure", ["stale", "late", "aged_during_inference", "write", "interrupt"]
)
def test_runner_faults_stop_commands_and_preserve_failure_logs(tmp_path, failure):
    clock = Clock()
    robot, policy = Robot(clock), Policy(clock)
    cameras = {view: Camera(clock) for view in CAMERAS}
    expected = RuntimeError
    max_age = 100
    if failure == "stale":
        cameras["wrist"].age_ms = 101
    elif failure == "late":
        policy.inference_ms = 41
    elif failure == "aged_during_inference":
        max_age, policy.inference_ms = 10, 20
    elif failure == "write":
        expected, robot.failure = OSError, OSError("write failed")
    elif failure == "interrupt":
        expected, robot.failure = KeyboardInterrupt, KeyboardInterrupt()
    with pytest.raises(expected):
        run_episode(
            policy,
            robot,
            cameras,
            tmp_path / "run",
            execute=True,
            steps=3,
            max_frame_age_ms=max_age,
            clock=clock,
            sleep=clock.sleep,
        )
    assert not robot.sent
    report = json.loads((tmp_path / "run/session.json").read_text())
    assert report["status"] == ("interrupted" if failure == "interrupt" else "failed")
    assert report["commands_sent"] == 0
    for history in policy.histories:
        np.testing.assert_array_equal(history, np.tile(robot.measured, (2, 1)))
    if failure != "stale":
        row = json.loads((tmp_path / "run/steps.jsonl").read_text().splitlines()[-1])
        assert "error" in row and "sent" not in row


def test_camera_duplicate_ids_do_not_refresh_age_and_uvc_converts_bgr_to_rgb():
    camera = RGBCamera("uvc:0", (360, 640))
    pixels = np.full((360, 640, 3), [10, 20, 30], np.uint8)
    camera._publish(pixels, 10, 1)
    camera._publish(pixels, 100, 1)
    assert camera.latest().received_ns == 10
    camera = RGBCamera("uvc:0", (360, 640))

    class Capture:
        released = False

        def read(self):
            camera._stop.set()
            return True, pixels

        def release(self):
            self.released = True

    camera.capture = Capture()
    camera._read_uvc()
    assert camera.capture.released
    np.testing.assert_array_equal(camera.latest().rgb[0, 0], [30, 20, 10])


def test_uvc_allows_only_startup_warmup_not_runtime_retries():
    camera = RGBCamera("uvc:1", (2, 3))
    capture = Mock()
    capture.read.side_effect = [(False, None), (True, np.zeros((2, 3, 3), np.uint8)), (False, None)]
    camera.capture = capture
    camera._read_uvc()
    assert camera.received == 1 and capture.read.call_count == 3
    capture.release.assert_called_once()
    with pytest.raises(RuntimeError, match="stopped delivering"):
        camera.latest()


def test_snapshot_timestamps_are_compared_after_callbacks_complete():
    clock = Clock()
    cameras = {view: Camera(clock) for view in CAMERAS}
    assert len(_frames(cameras, clock, 100_000_000)) == 2


def test_sdk_callbacks_copy_rgb_and_propagate_errors_to_control_loop():
    camera = RGBCamera("realsense:test", (360, 640))
    pixels = np.full((360, 640, 3), 73, np.uint8)

    class Frame:
        def get_data(self):
            return pixels

        def get_frame_number(self):
            return 1

        def get_timestamp(self):
            return 12.5

        def get_frame_timestamp_domain(self):
            return "hardware_clock"

    camera._callback(Frame())
    pixels[:] = 99
    assert camera.latest().rgb[0, 0, 0] == 73
    assert camera.latest().device_timestamp_ms == 12.5
    assert camera.latest().timestamp_domain == "hardware_clock"
    camera.image_size = (480, 640)
    camera._callback(Frame())
    with pytest.raises(RuntimeError, match="RGB uint8"):
        camera.latest()


def test_rgbd_callback_publishes_aligned_metres_and_rejects_reused_or_skewed_pairs():
    camera = RGBCamera("realsense:test", (2, 3), depth=True)
    frame = Mock()
    pair = frame.as_frameset.return_value
    color, raw = pair.get_color_frame.return_value, pair.get_depth_frame.return_value
    color.get_data.return_value = np.zeros((2, 3, 3), np.uint8)
    color.get_frame_number.return_value, raw.get_frame_number.return_value = 10, 21
    color.get_timestamp.return_value, raw.get_timestamp.return_value = 100.0, 99.0
    color.get_frame_timestamp_domain.return_value = raw.get_frame_timestamp_domain.return_value = (
        "global_time"
    )
    raw.get_units.return_value = 0.001
    camera.align = Mock()
    aligned = np.array([[0, 250, 800], [400, 600, 1100]], np.uint16)
    camera.align.process.return_value.get_depth_frame.return_value.get_data.return_value = aligned
    camera._rgbd_callback(frame)
    saved = camera.latest()
    np.testing.assert_allclose(saved.depth.metres, aligned * 0.001)
    assert saved.number == 10 and saved.depth.number == 21
    color.get_frame_number.return_value = 11
    camera._rgbd_callback(frame)
    assert camera.latest() is saved
    raw.get_frame_number.return_value = 22
    raw.get_timestamp.return_value = 20.0
    camera._rgbd_callback(frame)
    assert camera.latest() is saved
    raw.get_timestamp.return_value = 101.0
    camera._rgbd_callback(frame)
    assert camera.latest().depth.number == 22
