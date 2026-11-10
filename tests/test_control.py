import numpy as np
import pytest

from so101.config import ControlConfig
from so101.contracts import JointAction
from so101.control import JointTargetController, SafeJointController, SafetyResult
from so101.goal_env import SO101_COMMAND_CONTROL, SO101GoalEnv
from so101.hardware import LeRobotSO101


class FirstJointChecker:
    def check_path(self, _start, target, _gripper_start, _gripper_target):
        return SafetyResult(bool(target[0] <= 0.5), "first joint too large")


def test_controller_only_scales_unsafe_fk_path() -> None:
    config = ControlConfig(
        fps=10,
        max_velocity_deg_s=(100, 100, 100, 100, 100),
        max_acceleration_deg_s2=(1000, 1000, 1000, 1000, 1000),
        safety_scale_steps=4,
    )
    controller = SafeJointController(config, FirstJointChecker())
    command = controller.command(
        np.zeros(5),
        50,
        JointAction(np.array([1, 0, 0, 0, 0]), 100),
    )

    assert command.joint_target_deg[0] == 0.5
    assert command.gripper_target == 100
    assert command.safety_scale == 0.5
    assert command.limited
    assert not command.joint_limited
    assert command.fk_limited


def test_controller_uses_measured_position_as_command_origin() -> None:
    config = ControlConfig(
        fps=10,
        max_velocity_deg_s=(100, 100, 100, 100, 100),
        max_acceleration_deg_s2=(1000, 1000, 1000, 1000, 1000),
    )
    controller = SafeJointController(config, FirstJointChecker())
    measured = np.array([-1.0, 2, 3, 4, 5])
    command = controller.command(measured, 50, JointAction(np.array([1, 0, 0, 0, 0]), 50))

    assert command.joint_target_deg[0] == 0.0


def test_controller_limits_joint_acceleration_before_fk() -> None:
    config = ControlConfig(
        fps=10,
        max_velocity_deg_s=(100, 100, 100, 100, 100),
        max_acceleration_deg_s2=(10, 10, 10, 10, 10),
    )
    controller = SafeJointController(config, FirstJointChecker())
    command = controller.command(
        np.zeros(5),
        50,
        JointAction(np.array([-5, 0, 0, 0, 0]), 50),
    )

    assert command.joint_target_deg[0] == -0.1
    assert command.joint_limited
    assert not command.fk_limited


def test_command_relative_controller_brakes_at_joint_bounds() -> None:
    config = SO101_COMMAND_CONTROL
    controller = JointTargetController(config)
    controller.reset(np.zeros(5))
    targets = [controller.target_deg.copy()]
    for sign in (1, -1, 0):
        action = JointAction(np.full(5, sign * 5.7), 30)
        for _ in range(160):
            target = controller.propose(action).joint_target_deg
            controller.commit(target)
            targets.append(target)
    velocity = np.diff(targets, axis=0) * config.fps
    acceleration = np.diff(velocity, axis=0, prepend=np.zeros((1, 5))) * config.fps
    assert np.all(np.abs(velocity) <= np.asarray(config.max_velocity_deg_s) + 1e-8)
    assert np.all(np.abs(acceleration) <= np.asarray(config.max_acceleration_deg_s2) + 1e-8)
    np.testing.assert_allclose(np.max(targets, axis=0), config.joint_max_deg)
    np.testing.assert_allclose(np.min(targets, axis=0), config.joint_min_deg)
    np.testing.assert_array_equal(targets[-1], targets[-2])


def test_hardware_and_simulator_issue_the_same_command_sequence() -> None:
    class Driver:
        fail_next = True

        def send_action(self, action):
            if self.fail_next:
                self.fail_next = False
                raise OSError("write failed")
            return action

    config = SO101_COMMAND_CONTROL
    env = SO101GoalEnv(control=config)
    robot = LeRobotSO101.__new__(LeRobotSO101)
    robot.robot = Driver()
    controller = JointTargetController(config)
    try:
        observation, _ = env.reset(seed=1)
        initial = observation["observation"][9:14]
        controller.reset(initial)
        actions = np.random.default_rng(7).uniform(-1, 1, (60, 6)).astype(np.float32)
        with pytest.raises(OSError, match="write failed"):
            robot.send_joint_action(env.codec.decode_action(actions[0]), controller)
        np.testing.assert_array_equal(controller.target_deg, initial)
        for action in actions:
            observation, _, _, _, info = env.step(action)
            sent = robot.send_joint_action(env.codec.decode_action(action), controller)
            np.testing.assert_array_equal(
                sent, np.r_[info["joint_target_deg"], info["gripper_target"]]
            )
            np.testing.assert_array_equal(
                observation["observation"][25:31], sent.astype(np.float32)
            )
    finally:
        env.close()
