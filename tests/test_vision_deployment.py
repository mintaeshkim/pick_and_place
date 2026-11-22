import json
from dataclasses import asdict
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from agent.rlpd import RLPDConfig
from envs.so101_state.env import SO101_CONTROL, SO101_GOAL_SPEC, SO101_TASK, SO101GoalEnv
from envs.so101_vision.cameras import RGBCamera, RGBFrame
from envs.so101_vision.deployment import _frames, run_episode
from envs.so101_vision.env import SO101VisionEnv
from envs.so101_vision.observation import (
    CAMERAS,
    DEPTH_CONFIG,
    PROPRIO_DIM,
    RGB_SHAPE,
    VisionObservation,
)
from envs.so101_vision.policy import VisionActor, VisionJointPolicy
from envs.so101_vision.scene import render_views
from scripts.export_vision_policy import export_policy


@pytest.mark.parametrize("external_depth", [False, True])
def test_visual_export_matches_native_rgb_actor_and_excludes_privileged_state(
    tmp_path, external_depth
):
    config = RLPDConfig(hidden_dims=(16, 16), num_critics=2)
    actor = VisionActor(6, config, external_depth=external_depth).eval()
    if external_depth:
        with torch.no_grad():
            actor.depth_kernel.fill_(0.125)
    with SO101VisionEnv(external_depth=external_depth) as env:
        observation, _ = env.reset(seed=42)
        frames = render_views(env, env.render_sizes)
        if external_depth:
            frames["external_depth"] = env.world.render(
                "scene_camera", env.render_sizes["external"], depth=True
            )
        metadata = {
            "algorithm": "asymmetric visual GC-RLPD",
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
        export_policy(checkpoint, output)
        exported = torch.load(output, weights_only=False)
        assert not {"critic", "replay", "normalizer", "teacher"} & exported.keys()
        assert exported["training_step"] == 80000
        assert exported["render_config"] == env.render_config
        policy = VisionJointPolicy.load(output)
        assert not policy.actor.training
        assert not any(value.requires_grad for value in policy.actor.parameters())
        inputs = observation["actor"]
        with torch.inference_mode():
            expected = actor.deterministic(
                torch.from_numpy(inputs["proprio"]).unsqueeze(0),
                torch.from_numpy(inputs["rgb"]).unsqueeze(0),
                torch.from_numpy(inputs["depth"]).unsqueeze(0) if external_depth else None,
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
        self.metadata = {"goal_spec": asdict(SO101_GOAL_SPEC), "task_config": asdict(SO101_TASK)}
        self.clock, self.inference_ms = clock, inference_ms
        self.histories = []

    def action(self, frames, measured, history):
        self.histories.append(history)
        self.clock.sleep(self.inference_ms / 1000)
        return np.array([0.5, -0.5, 0.5, -0.5, 1, 0.3], np.float32)


def test_runner_matches_sim_commands_history_limits_and_25_hz(tmp_path):
    clock = Clock()
    robot = Robot(clock)
    actions = np.random.default_rng(42).uniform(-1, 1, (60, 6)).astype(np.float32)
    cameras = {view: Camera(clock) for view in CAMERAS}
    with SO101GoalEnv() as env:
        env.reset(seed=42)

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
    velocity = np.diff(np.vstack(([0, -43, 38, 55, 0], np.array(robot.sent)[:, :5])), axis=0) * 25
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
