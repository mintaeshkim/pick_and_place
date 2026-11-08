import mujoco
import numpy as np

from so101_pick_place import PickAndPlaceEnv
from so101_pick_place.config import ControlConfig


def test_environment_reset_and_step_are_vision_based() -> None:
    env = PickAndPlaceEnv(image_size=(180, 240))
    observation, info = env.reset(seed=7)

    assert observation["state"].shape == (22,)
    assert observation["pixels"].shape == (180, 240, 3)
    assert info["cube_detected"]
    assert np.linalg.norm(info["cube_position_estimated_m"] - info["cube_position_true_m"]) < 0.05

    observation, reward, terminated, truncated, info = env.step(
        np.array([0, 0, 0, 0, 0, 60], dtype=np.float32)
    )
    assert observation["state"].shape == (22,)
    assert reward == -1
    assert not terminated
    assert not truncated
    assert "safety_scale" in info
    assert not info["safety_intervened"]
    np.testing.assert_allclose(info["executed_action"][:5], 0)
    env.close()


def test_seed_reproduces_cube_and_goal() -> None:
    env = PickAndPlaceEnv(image_size=(120, 160))
    _, first = env.reset(seed=11)
    _, second = env.reset(seed=11)

    np.testing.assert_allclose(first["cube_position_true_m"], second["cube_position_true_m"])
    np.testing.assert_allclose(first["goal_xyz_m"], second["goal_xyz_m"])
    env.close()


def test_rgb_estimator_tracks_a_lifted_cube_in_3d() -> None:
    env = PickAndPlaceEnv()
    env.reset(seed=3)
    env.world.data.qpos[env.world.cube_qadr : env.world.cube_qadr + 3] = [0.25, 0.08, 0.10]
    mujoco.mj_forward(env.world.model, env.world.data)

    _, observation = env._observation()

    np.testing.assert_allclose(observation.cube.position_m, [0.25, 0.08, 0.10], atol=0.005)
    env.close()


def test_simulator_applies_measured_command_latency() -> None:
    delay = 2 / 30
    control = ControlConfig(joint_command_latency_s=(delay,) * 5)
    env = PickAndPlaceEnv(control=control, image_size=(120, 160))
    env.reset(seed=1)
    initial_control = env.world.data.ctrl[env.world.actuators].copy()
    action = np.array([1, 0, 0, 0, 0, 30], dtype=np.float32)

    env.step(action)
    np.testing.assert_allclose(env.world.data.ctrl[env.world.actuators], initial_control)
    env.step(action)
    np.testing.assert_allclose(env.world.data.ctrl[env.world.actuators], initial_control)
    env.step(action)
    assert env.world.data.ctrl[env.world.actuators[0]] != initial_control[0]
    env.close()
