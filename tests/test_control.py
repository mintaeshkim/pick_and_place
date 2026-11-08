import numpy as np

from pick_and_place.so101.config import ControlConfig
from pick_and_place.so101.contracts import JointAction
from pick_and_place.so101.control import SafeJointController, SafetyResult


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
