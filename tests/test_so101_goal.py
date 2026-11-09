import numpy as np

from so101.config import ControlConfig
from so101.env import HOME, build_model
from so101.goal_env import SO101_CONTROL, SO101_GOAL_SPEC, SO101GoalEnv
from so101.kinematics import MujocoIK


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
    np.testing.assert_allclose(state[3:6], observation["achieved_goal"])
    np.testing.assert_allclose(state[6:9], state[3:6] - state[:3])
    np.testing.assert_allclose(state[20:23], 0)
    np.testing.assert_allclose(env.max_cartesian_delta_m, np.array([0.004] * 3))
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
    target = np.array([0.26, 0.0, 0.18])

    for _ in range(100):
        error = target - env.base.world.gripper_position
        action = np.append(np.clip(error / env.max_cartesian_delta_m, -1.0, 1.0), 1.0)
        env.step(action.astype(np.float32))

    assert np.linalg.norm(target - env.base.world.gripper_position) < 0.01
    env.close()


def test_full_reset_controller_can_grasp_and_lift_without_safety_blocking() -> None:
    env = SO101GoalEnv()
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
    # The sampled servo reaches the goal through a finite-bandwidth internal profile.
    info = move(env.base.world.gripper_position + [0, 0, 0.08], -1.0, 50)

    assert info["max_cube_height_m"] > 0.08
    assert info["cube_gripper_contact"]
    assert fk_interventions == 0
    env.close()
