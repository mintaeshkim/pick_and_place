import numpy as np
import pytest

from envs.so101_state.config import ControlConfig
from envs.so101_state.env import SO101_CONTROL, SO101_GOAL_SPEC, SO101GoalEnv
from envs.so101_state.kinematics import MujocoIK
from envs.so101_state.normalization import JointPolicyCodec
from envs.so101_state.simulation import HOME, build_model


def test_iterative_ik_tracks_xyz_and_preferred_posture() -> None:
    config = ControlConfig(
        fps=25,
        max_cartesian_velocity_m_s=(0.1, 0.1, 0.1),
        max_acceleration_deg_s2=(10_000,) * 5,
    )
    ik = MujocoIK(build_model(), config)
    action = ik.solve(HOME[:5], HOME[5], np.array([0.004, -0.002, 0.003]), 50)
    target = HOME[:5] + action.delta_q_deg

    assert ik.last_position_error_m < config.ik_tolerance_m
    assert config.minimum_gripper_pitch_deg <= target[1:4].sum()
    assert target[1:4].sum() <= config.preferred_gripper_pitch_deg
    assert np.all(target >= config.joint_min_deg)
    assert np.all(target <= config.joint_max_deg)


def test_ik_limits_consecutive_command_acceleration() -> None:
    config = ControlConfig(fps=25)
    ik = MujocoIK(build_model(), config)
    first = ik.solve(HOME[:5], HOME[5], np.array([0.004, 0.0, 0.0]), 50)
    first_target = HOME[:5] + first.delta_q_deg
    first_velocity = (first_target - HOME[:5]) * config.fps
    ik.commit(first_target)

    second = ik.solve(HOME[:5], HOME[5], np.array([-0.004, 0.0, 0.0]), 50)
    second_target = HOME[:5] + second.delta_q_deg
    second_velocity = (second_target - first_target) * config.fps
    acceleration_step = np.asarray(config.max_acceleration_deg_s2) / config.fps

    assert np.all(np.abs(first_velocity) <= acceleration_step + 1e-6)
    assert np.all(np.abs(second_velocity - first_velocity) <= acceleration_step + 1e-6)


def test_goal_environment_uses_deployable_contract() -> None:
    env = SO101GoalEnv()
    observation, _ = env.reset(seed=4)
    state = observation["observation"]

    assert state.shape == (SO101_GOAL_SPEC.observation_dim,)
    assert state.shape == (37,)
    np.testing.assert_allclose(state[3:6], observation["achieved_goal"])
    np.testing.assert_allclose(state[6:9], state[3:6] - state[:3])
    np.testing.assert_allclose(state[20:23], 0)
    np.testing.assert_allclose(state[25:].reshape(2, 6), np.tile(HOME, (2, 1)))
    assert SO101_CONTROL.joint_command_latency_s == (0.04,) * 5
    env.close()


def test_joint_action_bypasses_ik_and_fk_and_keeps_latency() -> None:
    env = SO101GoalEnv()
    env.reset(seed=2)
    world = env.world
    initial = world.data.ctrl[world.actuators].copy()
    measured = world.joint_state()
    action = np.array([0.5, -0.25, 1.0, -1.0, 0.3, -1.0], np.float32)
    observation, reward, _, truncated, info = env.step(action)

    delta = action[:5] * np.rad2deg(SO101_CONTROL.max_joint_delta_rad)
    np.testing.assert_allclose(info["raw_action"][:5], delta)
    step_limit = np.asarray(SO101_CONTROL.max_acceleration_deg_s2) / SO101_CONTROL.fps**2
    first_target = measured[:5] + np.clip(delta, -step_limit, step_limit)
    np.testing.assert_allclose(info["joint_target_deg"], first_target)
    assert info["raw_action"][5] == 0.0
    np.testing.assert_allclose(info["actuator_target_rad"], initial)
    issued = np.r_[info["joint_target_deg"], info["gripper_target"]]
    np.testing.assert_allclose(observation["observation"][25:31], issued)
    np.testing.assert_allclose(observation["observation"][31:37], measured)
    assert reward == info["goal_reward"] - info["command_change_cost"]
    assert not truncated

    observation, _, _, _, info = env.step(np.zeros(6, np.float32))
    np.testing.assert_allclose(observation["observation"][31:37], issued)
    np.testing.assert_allclose(
        observation["observation"][25:31], np.r_[info["joint_target_deg"], info["gripper_target"]]
    )
    expected = np.deg2rad(first_target)
    np.testing.assert_allclose(world.data.ctrl[world.actuators[:5]], expected, atol=1e-7)
    assert world.data.ctrl[world.actuators[5]] == initial[5]
    env.step(np.zeros(6, np.float32))
    assert world.data.ctrl[world.actuators[5]] == world.position_low[5]

    for _ in range(SO101_GOAL_SPEC.horizon - 3):
        _, _, _, truncated, _ = env.step(np.zeros(6, np.float32))
    assert truncated
    observation, _ = env.reset(seed=2)
    np.testing.assert_allclose(observation["observation"][25:].reshape(2, 6), np.tile(HOME, (2, 1)))
    env.close()


def test_joint_targets_keep_position_bounds_and_use_native_position_actuators() -> None:
    env = SO101GoalEnv()
    env.reset(seed=0)
    world = env.world
    env.joint_controller.reset(np.asarray(SO101_CONTROL.joint_max_deg))
    _, _, _, _, info = env.step(np.ones(6, np.float32))

    np.testing.assert_allclose(info["joint_target_deg"], SO101_CONTROL.joint_max_deg)
    np.testing.assert_allclose(world.model.actuator_gainprm[world.actuators, 0], 250)
    np.testing.assert_allclose(world.model.actuator_biasprm[world.actuators, 1], -250)
    np.testing.assert_allclose(world.model.actuator_biasprm[world.actuators, 2], -5)
    assert not hasattr(world, "servo")
    env.close()


def test_joint_action_codec_round_trips_and_rejects_invalid_values() -> None:
    codec = JointPolicyCodec(SO101_CONTROL)
    action = np.array([-1, -0.3, 0, 0.5, 1, 0.7], np.float32)
    np.testing.assert_allclose(codec.encode_action(codec.decode_action(action)), action)
    with pytest.raises(ValueError, match="finite"):
        codec.decode_action(np.full(6, np.nan))
