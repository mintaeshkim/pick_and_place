import numpy as np

from so101.config import ControlConfig
from so101.env import HOME, build_model
from so101.goal_env import SO101_CONTROL, SO101_GOAL_SPEC, SO101GoalEnv
from so101.kinematics import MujocoIK


def test_iterative_ik_tracks_xyz_and_preferred_posture() -> None:
    config = ControlConfig(fps=25)
    ik = MujocoIK(build_model(), config)
    action = ik.solve(HOME[:5], HOME[5], np.array([0.008, -0.004, 0.006]), 50)
    target = HOME[:5] + action.delta_q_deg

    assert ik.last_position_error_m < config.ik_tolerance_m
    assert np.isclose(target[1:4].sum(), config.preferred_gripper_pitch_deg, atol=1e-5)
    assert np.isclose(target[4] - target[0], config.preferred_gripper_roll_offset_deg, atol=1e-5)
    assert np.all(target >= config.joint_min_deg)
    assert np.all(target <= config.joint_max_deg)


def test_goal_environment_uses_deployable_contract() -> None:
    env = SO101GoalEnv()
    observation, _ = env.reset(seed=4)
    state = observation["observation"]

    assert state.shape == (SO101_GOAL_SPEC.observation_dim,)
    np.testing.assert_allclose(state[3:6], observation["achieved_goal"])
    np.testing.assert_allclose(state[6:9], state[3:6] - state[:3])
    np.testing.assert_allclose(state[20:23], 0)
    np.testing.assert_allclose(env.max_cartesian_delta_m, np.array([0.008] * 3))
    assert SO101_CONTROL.joint_command_latency_s == (0.04,) * 5
    env.close()


def test_goal_action_horizon_and_safety_are_shared_with_base_controller() -> None:
    env = SO101GoalEnv()
    env.reset(seed=2)
    action = np.array([0.5, -0.25, 1.0, -1.0], np.float32)
    _, _, _, truncated, info = env.step(action)

    np.testing.assert_allclose(info["raw_action"][:3], action[:3] * env.max_cartesian_delta_m)
    assert info["raw_action"][3] == 0.0
    assert "joint_limited" in info and "fk_limited" in info
    assert not truncated

    for _ in range(SO101_GOAL_SPEC.horizon - 1):
        _, _, _, truncated, _ = env.step(np.zeros(4, np.float32))
    assert truncated
    env.close()


def test_closed_loop_controller_reaches_a_deployment_workspace_target() -> None:
    env = SO101GoalEnv()
    env.reset(seed=3)
    target = np.array([0.24, 0.0, 0.18])

    for _ in range(100):
        error = target - env.base.world.gripper_position
        action = np.append(np.clip(error / env.max_cartesian_delta_m, -1.0, 1.0), 1.0)
        env.step(action.astype(np.float32))

    assert np.linalg.norm(target - env.base.world.gripper_position) < 0.01
    env.close()
