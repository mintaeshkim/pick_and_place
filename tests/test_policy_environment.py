from pathlib import Path

import mujoco
import numpy as np

from so101 import NormalizedEnv, PickAndPlaceEnv, PolicyCodec
from so101.config import TaskConfig
from so101.evaluation import evaluate_policy, load_evaluation_tasks

ROOT = Path(__file__).parents[1]


def test_3d_goal_resets_are_seeded_and_mostly_airborne() -> None:
    env = PickAndPlaceEnv(observation_source="oracle", include_pixels=False)
    first, first_info = env.reset(seed=4)
    second, second_info = env.reset(seed=4)

    np.testing.assert_allclose(first["state"], second["state"])
    np.testing.assert_allclose(first_info["goal_xyz_m"], second_info["goal_xyz_m"])
    heights = [env.reset(seed=seed)[1]["goal_xyz_m"][2] for seed in range(100)]
    assert sum(height > env.task.table_goal_height_m for height in heights) > 70
    env.close()


def test_sparse_reward_is_distance_only_and_her_compatible() -> None:
    env = PickAndPlaceEnv(observation_source="oracle", include_pixels=False)
    env.reset(
        seed=2,
        options={"cube_xy_m": [0.2, 0.0], "goal_xyz_m": [0.25, 0.0, 0.1]},
    )
    assert env.compute_reward([0.2, 0.0, 0.015], env.goal_xyz) == -1

    env.world.data.qpos[env.world.cube_qadr : env.world.cube_qadr + 3] = env.goal_xyz
    env.world.data.qvel[env.world.cube_dadr : env.world.cube_dadr + 6] = 0
    mujoco.mj_forward(env.world.model, env.world.data)
    _, reward, terminated, _, info = env.step(np.array([0, 0, 0, 50], dtype=np.float32))

    assert reward == 0
    assert info["is_success"]
    assert not terminated
    env.close()


def test_policy_codec_and_normalized_wrapper_round_trip() -> None:
    codec = PolicyCodec()
    env = PickAndPlaceEnv(observation_source="oracle", include_pixels=False)
    state = env.reset(seed=1)[0]["state"]
    normalized = np.array([1, -1, 0.5, 0.5], dtype=np.float32)
    raw_action = codec.decode_action(normalized, state)
    encoded = codec.encode_action(raw_action, state)
    decoded = codec.decode_action(encoded, state)
    np.testing.assert_allclose(encoded, normalized)
    np.testing.assert_allclose(decoded.as_vector(), raw_action.as_vector())
    env.close()

    env = NormalizedEnv(PickAndPlaceEnv(observation_source="oracle", include_pixels=False), codec)
    observation, _ = env.reset(seed=1)
    assert env.observation_space.contains(observation)
    observation, _, _, _, info = env.step(np.array([0, 0, 0, 1], np.float32))
    assert env.observation_space.contains(observation)
    np.testing.assert_allclose(info["raw_action"][:3], 0)
    assert info["raw_action"][3] == 100
    env.close()


def test_cartesian_action_uses_deployment_joint_limits() -> None:
    env = NormalizedEnv(PickAndPlaceEnv(observation_source="oracle", include_pixels=False))
    env.reset(seed=0)
    initial_height = env.unwrapped.world.gripper_position[2]
    _, _, _, _, info = env.step(np.array([0, 0, 1, 0], np.float32))

    assert info["requested_action"].shape == (4,)
    assert info["ik_joint_action"].shape == (6,)
    assert info["joint_target_deg"].shape == (5,)
    assert not info["joint_limited"]
    maximum_first_step = (
        np.asarray(env.unwrapped.control_config.max_acceleration_deg_s2)
        / env.unwrapped.control_config.fps**2
    )
    assert np.all(
        np.abs(info["joint_target_deg"] - info["measured_joint_deg"]) <= maximum_first_step + 1e-6
    )
    assert info["ik_position_error_m"] <= np.linalg.norm(info["requested_action"][:3])
    assert 0 < info["ik_joint_scale"] <= 1.0
    for _ in range(9):
        env.step(np.array([0, 0, 1, 0], np.float32))
    assert env.unwrapped.world.gripper_position[2] > initial_height
    env.close()


def test_scripted_cartesian_grasp_and_lift() -> None:
    env = PickAndPlaceEnv(observation_source="oracle", include_pixels=False)
    _, reset_info = env.reset(seed=0, options={"stage": "grasp_ready"})
    initial_height = float(reset_info["cube_position_true_m"][2])

    for step in range(80):
        delta_z = 0.0 if step < 30 else 0.003
        _, _, _, _, info = env.step(np.array([0, 0, delta_z, 16], np.float32))

    assert info["cube_position_true_m"][2] > initial_height + 0.08
    assert info["cube_gripper_contact"]
    assert not info["fk_limited"]
    env.close()


def test_fixed_evaluation_suite_and_report(tmp_path: Path) -> None:
    tasks = load_evaluation_tasks(ROOT / "configs/evaluation_tasks.json")
    assert len(tasks) == 20
    env = NormalizedEnv(
        PickAndPlaceEnv(
            task=TaskConfig(episode_seconds=1 / 30),
            observation_source="oracle",
            include_pixels=False,
        )
    )

    report = evaluate_policy(
        env,
        lambda _: np.array([0, 0, 0, 1], np.float32),
        tasks[:2],
    )
    assert report.summary["episodes"] == 2
    assert report.summary["success_rate"] == 0
    assert report.summary["successes_per_minute"] == 0
    report.save(tmp_path / "evaluation.json")
    assert (tmp_path / "evaluation.json").is_file()
    env.close()
