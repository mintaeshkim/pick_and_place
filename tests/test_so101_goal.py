import numpy as np
import pytest

from so101.config import ControlConfig
from so101.env import HOME, build_model
from so101.goal_env import SO101_CONTROL, SO101_GOAL_SPEC, SO101GoalEnv
from so101.kinematics import MujocoIK
from so101.normalization import JointPolicyCodec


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
    np.testing.assert_allclose(env.max_cartesian_delta_m, np.array([0.004] * 3))
    assert SO101_CONTROL.joint_command_latency_s == (0.04,) * 5
    env.close()


def test_joint_action_bypasses_ik_and_fk_and_keeps_latency() -> None:
    env = SO101GoalEnv()
    env.reset(seed=2)
    world = env.base.world
    initial = world.data.ctrl[world.actuators].copy()
    measured = world.joint_state()
    action = np.array([0.5, -0.25, 1.0, -1.0, 0.3, -1.0], np.float32)
    observation, reward, _, truncated, info = env.step(action)

    delta = action[:5] * np.rad2deg(SO101_CONTROL.max_joint_delta_rad)
    np.testing.assert_allclose(info["raw_action"][:5], delta)
    np.testing.assert_allclose(info["joint_target_deg"], measured[:5] + delta, atol=1e-6)
    assert info["raw_action"][5] == 0.0
    assert env.base.controller is None
    assert "ik_joint_action" not in info and "fk_limited" not in info
    np.testing.assert_allclose(info["actuator_target_rad"], initial)
    issued = np.r_[info["joint_target_deg"], info["gripper_target"]]
    np.testing.assert_allclose(observation["observation"][25:31], issued)
    np.testing.assert_allclose(observation["observation"][31:37], measured)
    assert reward == env.compute_reward(observation["achieved_goal"], observation["desired_goal"])
    assert not truncated

    observation, _, _, _, info = env.step(np.zeros(6, np.float32))
    np.testing.assert_allclose(observation["observation"][31:37], issued)
    np.testing.assert_allclose(
        observation["observation"][25:31], np.r_[info["joint_target_deg"], info["gripper_target"]]
    )
    expected = np.deg2rad(measured[:5] + delta)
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


def test_command_history_changes_only_observations_not_physics_or_reward() -> None:
    current, legacy = SO101GoalEnv(), SO101GoalEnv(command_history_steps=0)
    try:
        current.reset(seed=11)
        legacy.reset(seed=11)
        for action in np.random.default_rng(7).uniform(-1, 1, (30, 6)).astype(np.float32):
            new, reward, terminated, truncated, info = current.step(action)
            old, old_reward, old_terminated, old_truncated, old_info = legacy.step(action)
            np.testing.assert_array_equal(new["observation"][:25], old["observation"])
            np.testing.assert_array_equal(new["achieved_goal"], old["achieved_goal"])
            np.testing.assert_array_equal(info["joint_target_deg"], old_info["joint_target_deg"])
            assert (reward, terminated, truncated) == (old_reward, old_terminated, old_truncated)
    finally:
        current.close()
        legacy.close()


def test_joint_targets_keep_position_bounds_and_use_native_position_actuators() -> None:
    env = SO101GoalEnv()
    env.reset(seed=0)
    world = env.base.world
    world.data.qpos[world.qadr[:5]] = np.deg2rad(SO101_CONTROL.joint_max_deg)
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


def test_closed_loop_controller_reaches_a_deployment_workspace_target() -> None:
    env = SO101GoalEnv(action_mode="cartesian")
    env.reset(seed=3)
    target = np.array([0.26, 0.0, 0.18])

    for _ in range(100):
        error = target - env.base.world.gripper_position
        action = np.append(np.clip(error / env.max_cartesian_delta_m, -1.0, 1.0), 1.0)
        env.step(action.astype(np.float32))

    assert np.linalg.norm(target - env.base.world.gripper_position) < 0.01
    env.close()


def test_full_reset_controller_can_grasp_and_lift_without_safety_blocking() -> None:
    env = SO101GoalEnv(action_mode="cartesian")
    _, reset_info = env.reset(seed=3)
    cube = np.asarray(reset_info["cube_position_true_m"])
    fk_interventions = 0

    def move(target: np.ndarray, gripper: float, steps: int) -> dict:
        nonlocal fk_interventions
        for _ in range(steps):
            error = target - env.base.world.gripper_position
            action = np.append(
                np.clip(error / env.max_cartesian_delta_m, -1.0, 1.0), gripper
            ).astype(np.float32)
            _, _, _, _, info = env.step(action)
            fk_interventions += int(info["fk_limited"])
        return info

    move(cube + [0, 0, 0.06], 1.0, 35)
    move(cube + [0, 0, 0.005], 1.0, 30)
    move(env.base.world.gripper_position, -1.0, 20)
    info = move(env.base.world.gripper_position + [0, 0, 0.08], -1.0, 50)

    assert info["max_cube_height_m"] > 0.08
    assert info["cube_gripper_contact"]
    assert fk_interventions == 0
    env.close()
