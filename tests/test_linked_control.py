from dataclasses import replace

import numpy as np
import pytest

from config import TrainingConfig
from robot.control import ActionBoundsError, JointAction, JointPolicyCodec, JointTargetController
from task.env import SO101_CONTROL, SO101_TASK, FrameEnv


def test_linked_action_contract_and_limits():
    control = replace(SO101_CONTROL, link_wrist_to_pan=True)
    codec, controller = JointPolicyCodec(control), JointTargetController(control)
    start = np.array([0.0, -43.0, 38.0, 55.0, -90.0])
    controller.reset(start)
    action = np.array([0.4, -0.2, 0.3, -0.9, 0.8])
    np.testing.assert_allclose(codec.encode_action(codec.decode_action(action)), action)
    with pytest.raises(ValueError):
        codec.decode_action(np.zeros(6))
    with pytest.raises(ActionBoundsError):
        codec.encode_action(JointAction(np.array([1, 0, 0, 0, -1]), 20))
    path = [start]
    for pan in [-1] * 100 + [1] * 140 + [-1, 1] * 50:
        target = controller.propose(codec.decode_action(np.array([pan, 0, 0, 0, 0])))
        controller.commit(target.joint_target_deg)
        path.append(controller.target_deg)
    path = np.stack(path)
    np.testing.assert_allclose(path[:, 4], path[:, 0] - 90, atol=1e-9)
    np.testing.assert_allclose([path[:, 0].min(), path[:, 0].max()], [-67, 110])
    v = np.diff(path, axis=0) * control.fps
    assert (abs(v) <= np.asarray(control.max_velocity_deg_s) + 1e-8).all()
    assert (
        abs(np.diff(v, axis=0)) * control.fps <= np.asarray(control.max_acceleration_deg_s2) + 1e-8
    ).all()
    controller.reset(start + [0, 0, 0, 0, 2])
    first = controller.propose(codec.decode_action(np.zeros(5))).joint_target_deg
    assert (
        abs(first[4] - controller.target_deg[4])
        <= control.max_acceleration_deg_s2[4] / control.fps**2 + 1e-8
    )
    with pytest.raises(ValueError, match="home"):
        controller.reset(np.zeros(5))


def test_linked_recipe():
    control = replace(SO101_CONTROL, link_wrist_to_pan=True)
    with pytest.raises(ValueError, match="home"):
        FrameEnv(task=replace(SO101_TASK, home_wrist_roll_deg=0), control=control)
    with FrameEnv(task=replace(SO101_TASK, home_wrist_roll_deg=-90), control=control) as env:
        env.reset(seed=10)
        assert env.goal_spec.action_dim == env.action_space.shape[0] == 5
        env.step(env.action_space.sample())
    assert TrainingConfig.for_stage("state", linked_wrist=True).total_steps == 1_000_000
    assert TrainingConfig.for_stage("rgb", linked_wrist=True).total_steps == 3_000_000
    assert TrainingConfig.for_stage("rgb").total_steps == 2_000_000
