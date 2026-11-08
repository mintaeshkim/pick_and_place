from dataclasses import replace

import numpy as np
import pytest

from pick_and_place.so101 import PickAndPlaceEnv
from pick_and_place.so101.config import ResetConfig
from pick_and_place.so101.curriculum import CurriculumManager, CurriculumPhase


def test_training_resets_cover_grasped_ready_pregrasp_and_full() -> None:
    env = PickAndPlaceEnv(observation_source="oracle", include_pixels=False)

    _, grasped = env.reset(seed=2, options={"stage": "grasped"})
    assert grasped["reset_stage"] == "grasped"
    assert grasped["cube_gripper_contact"]
    assert grasped["cube_position_true_m"][2] > env.task.table_goal_height_m

    _, ready = env.reset(seed=2, options={"stage": "grasp_ready"})
    assert ready["reset_stage"] == "grasp_ready"
    assert np.isclose(ready["cube_position_true_m"][2], env.task.table_goal_height_m)
    assert ready["cube_gripper_contact"]

    _, pregrasp = env.reset(seed=2, options={"stage": "pregrasp"})
    assert pregrasp["reset_stage"] == "pregrasp"
    assert np.isclose(pregrasp["cube_position_true_m"][2], env.task.table_goal_height_m)

    _, full = env.reset(seed=2, options={"stage": "full"})
    assert full["reset_stage"] == "full"
    np.testing.assert_allclose(env.world.joint_state(), [0, -60, 60, 35, 0, 30], atol=0.2)
    env.close()


def test_curriculum_promotes_and_round_trips() -> None:
    phases = (
        CurriculumPhase("easy", ResetConfig((1, 0, 0, 0)), "grasped", 0.5, 2, 3),
        CurriculumPhase("full", ResetConfig((0, 0, 0, 1)), None, None, 2, 3),
    )
    manager = CurriculumManager(phases)
    assert not manager.record("grasped", False)

    restored = CurriculumManager(phases)
    restored.load_state_dict(manager.state_dict())
    assert restored.record("grasped", True)
    assert restored.phase.name == "full"


def test_curriculum_can_start_from_grasp_phase() -> None:
    manager = CurriculumManager(start_phase="grasp")
    assert manager.phase.name == "grasp"
    assert manager.phase.reset.air_goal_probability == 1.0
    with pytest.raises(ValueError, match="unknown curriculum start phase"):
        CurriculumManager(start_phase="missing")


def test_reset_distribution_changes_without_rebuilding() -> None:
    env = PickAndPlaceEnv(observation_source="oracle", include_pixels=False)
    env.set_reset_distribution(ResetConfig((1, 0, 0, 0)))
    assert env.reset(seed=1)[1]["reset_stage"] == "grasped"
    env.set_reset_distribution(replace(ResetConfig(), stage_weights=(0, 0, 1, 0)))
    assert env.reset(seed=1)[1]["reset_stage"] == "pregrasp"
    env.close()


def test_grasp_and_pick_phases_use_only_air_goals() -> None:
    env = PickAndPlaceEnv(observation_source="oracle", include_pixels=False)
    manager = CurriculumManager()

    for phase_index in (1, 2):
        manager.phase_index = phase_index
        manager.apply(env)
        for seed in range(10):
            goal_z = env.reset(seed=seed)[1]["goal_xyz_m"][2]
            assert goal_z >= env.task.air_goal_height_m[0]

    env.close()
