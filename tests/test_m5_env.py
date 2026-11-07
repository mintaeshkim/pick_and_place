from pathlib import Path

import mujoco
import numpy as np

from so101_pick_place import NormalizedEnv, PickAndPlaceEnv, PolicyCodec
from so101_pick_place.config import CurriculumConfig, TaskConfig
from so101_pick_place.contracts import JointAction
from so101_pick_place.evaluation import evaluate_policy, load_evaluation_tasks

ROOT = Path(__file__).parents[1]


def test_curriculum_resets_are_physical_and_seeded() -> None:
    curriculum = CurriculumConfig(stage_weights=(1, 1, 1))
    env = PickAndPlaceEnv(curriculum=curriculum, observation_source="oracle", include_pixels=False)

    for stage in ("place", "grasp", "full"):
        first, first_info = env.reset(seed=4, options={"stage": stage})
        second, second_info = env.reset(seed=4, options={"stage": stage})
        np.testing.assert_allclose(first["state"], second["state"], atol=1e-5)
        assert first_info["curriculum_stage"] == stage
        assert second_info["curriculum_stage"] == stage
        assert first_info["has_lifted"] == (stage == "place")

    env.close()


def test_success_requires_prior_lift() -> None:
    env = PickAndPlaceEnv(observation_source="oracle", include_pixels=False)
    env.reset(seed=2)
    env.world.data.qpos[env.world.cube_qadr : env.world.cube_qadr + 3] = [*env.goal_xy, 0.015]
    env.world.data.qvel[env.world.cube_dadr : env.world.cube_dadr + 6] = 0
    mujoco.mj_forward(env.world.model, env.world.data)
    open_gripper = np.array([0, 0, 0, 0, 0, 100], dtype=np.float32)

    for _ in range(20):
        _, reward, terminated, _, info = env.step(open_gripper)
    assert not terminated
    assert reward == 0
    assert not info["has_lifted"]

    env.has_lifted = True
    for _ in range(round(env.task.success_hold_seconds * env.task.fps)):
        _, reward, terminated, _, info = env.step(open_gripper)
    assert terminated
    assert reward == 1
    assert info["is_success"]
    env.close()


def test_policy_codec_and_normalized_wrapper_round_trip() -> None:
    codec = PolicyCodec()
    raw_action = JointAction(np.array([1, -1, 0.5, 0, 2]), 75)
    normalized = codec.encode_action(raw_action)
    decoded = codec.decode_action(normalized)
    np.testing.assert_allclose(decoded.as_vector(), raw_action.as_vector())

    env = NormalizedEnv(PickAndPlaceEnv(observation_source="oracle", include_pixels=False), codec)
    observation, _ = env.reset(seed=1)
    assert env.observation_space.contains(observation)
    observation, _, _, _, info = env.step(np.array([0, 0, 0, 0, 0, 1], np.float32))
    assert env.observation_space.contains(observation)
    np.testing.assert_allclose(info["raw_action"][:5], 0)
    assert info["raw_action"][5] == 100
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
        lambda _: np.array([0, 0, 0, 0, 0, 1], np.float32),
        tasks[:2],
    )
    assert report.summary["episodes"] == 2
    assert report.summary["success_rate"] == 0
    assert report.summary["successes_per_minute"] == 0
    report.save(tmp_path / "evaluation.json")
    assert (tmp_path / "evaluation.json").is_file()
    env.close()
