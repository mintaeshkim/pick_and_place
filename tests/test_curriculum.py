from dataclasses import replace

import numpy as np

from so101_pick_place import PickAndPlaceEnv
from so101_pick_place.config import ResetConfig
from so101_pick_place.curriculum import CurriculumManager, CurriculumPhase


def test_training_resets_cover_grasped_pregrasp_and_full() -> None:
    env = PickAndPlaceEnv(observation_source="oracle", include_pixels=False)

    _, grasped = env.reset(seed=2, options={"stage": "grasped"})
    assert grasped["reset_stage"] == "grasped"
    assert grasped["cube_gripper_contact"]
    assert grasped["cube_position_true_m"][2] > env.task.table_goal_height_m

    _, pregrasp = env.reset(seed=2, options={"stage": "pregrasp"})
    assert pregrasp["reset_stage"] == "pregrasp"
    assert np.isclose(pregrasp["cube_position_true_m"][2], env.task.table_goal_height_m)

    _, full = env.reset(seed=2, options={"stage": "full"})
    assert full["reset_stage"] == "full"
    np.testing.assert_allclose(env.world.joint_state(), [0, -60, 60, 35, 0, 30], atol=0.2)
    env.close()


def test_curriculum_promotes_and_round_trips() -> None:
    phases = (
        CurriculumPhase("easy", ResetConfig((1, 0, 0)), "grasped", 0.5, 2, 3),
        CurriculumPhase("full", ResetConfig((0, 0, 1)), None, None, 2, 3),
    )
    manager = CurriculumManager(phases)
    assert not manager.record("grasped", False)

    restored = CurriculumManager(phases)
    restored.load_state_dict(manager.state_dict())
    assert restored.record("grasped", True)
    assert restored.phase.name == "full"


def test_reset_distribution_changes_without_rebuilding() -> None:
    env = PickAndPlaceEnv(observation_source="oracle", include_pixels=False)
    env.set_reset_distribution(ResetConfig((1, 0, 0)))
    assert env.reset(seed=1)[1]["reset_stage"] == "grasped"
    env.set_reset_distribution(replace(ResetConfig(), stage_weights=(0, 1, 0)))
    assert env.reset(seed=1)[1]["reset_stage"] == "pregrasp"
    env.close()
