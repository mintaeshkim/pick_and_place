import numpy as np
import pytest

from envs.so101_state.contracts import JointAction
from envs.so101_state.control import JointTargetController
from envs.so101_state.env import SO101_CONTROL, SO101GoalEnv
from envs.so101_state.hardware import LeRobotSO101


def test_command_relative_controller_brakes_at_joint_bounds() -> None:
    config = SO101_CONTROL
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

    config = SO101_CONTROL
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


def test_hardware_adapter_returns_driver_setpoint_and_rejects_invalid_command():
    class Driver:
        def send_action(self, action):
            return {key: round(value, 1) for key, value in action.items()}

    robot = LeRobotSO101.__new__(LeRobotSO101)
    robot.robot = Driver()
    assert robot.send(np.full(6, 0.123)).tolist() == [0.1] * 6
    with pytest.raises(ValueError):
        robot.send(np.full(6, float("nan")))
