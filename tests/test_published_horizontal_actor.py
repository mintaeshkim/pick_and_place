"""Published horizontal actor: check the hardware contract without opening any device."""

from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

import deploy
from robot.control import JointPolicyCodec, JointTargetController
from task.observations import CAMERAS

POLICY = (
    Path(__file__).resolve().parents[1]
    / "data/deployment/visual_actor_horizontal_critic_state_only_2910000_placement85pct.pt"
)
HOME = np.array([0, -43, 38, 55, -90, 30], dtype=np.float32)


def test_published_action_matches_training_export_and_drives_six_motors():
    actor = deploy.VisionJointPolicy.load(POLICY)
    assert actor.metadata["training_step"] == 2910000
    assert (
        actor.metadata["source_sha256"]
        == "e907eba42787dbbe3fd542f3c26114cc8181a530384366da231c9feb5657aeda"
    )
    rng = np.random.default_rng(101)
    frames = {v: rng.integers(0, 256, (*actor.camera_sizes[v], 3), dtype=np.uint8) for v in CAMERAS}
    history = np.tile(HOME, (2, 1)) + np.array([[0, 1, 1, 0, 0, 2], [1, -1, -1, 1, 1, -2]])
    action = actor.action(frames, HOME, history)
    # Reference from the server's original best-checkpoint actor, using the same inputs.
    np.testing.assert_allclose(
        action,
        [-0.92088169, -0.16192612, -0.14351597, 0.63271016, 0.82879549],
        atol=2e-5,
        rtol=0,
    )
    controller = JointTargetController(actor.control)
    controller.reset(HOME[:5])
    target = controller.propose(JointPolicyCodec(actor.control).decode_action(action))
    np.testing.assert_allclose(
        np.r_[target.joint_target_deg, target.gripper_target],
        [-0.288, -43.288, 37.712, 55.288, -90.288, 91.43977],
        atol=8e-4,
        rtol=0,
    )
    with pytest.raises(ValueError, match="home"):
        controller.reset([0, -43, 38, 55, 0])


def test_home_only_previews_policy_home_and_refuses_old_wrist_pose(monkeypatch, capsys):
    robot = Mock()
    monkeypatch.setattr(deploy, "LeRobotSO101", lambda *a, **kw: nullcontext(robot))
    args = ["--home-only", "--policy", str(POLICY), "--port", "mock"]
    robot.read.return_value = HOME + [0, 0, 0, 0, 4, 0]
    deploy.main(args)
    assert '"status": "preview"' in capsys.readouterr().out
    robot.read.return_value = HOME + [0, 0, 0, 0, 90, 0]
    with pytest.raises(ValueError, match="45 degrees"):
        deploy.main(args)
    robot.send.assert_not_called()
