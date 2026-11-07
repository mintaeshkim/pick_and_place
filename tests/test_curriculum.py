from dataclasses import replace
from pathlib import Path

import numpy as np

from so101_pick_place import HistoryEnv, NormalizedEnv, PickAndPlaceEnv, PolicyCodec
from so101_pick_place.config import CurriculumConfig, TaskConfig
from so101_pick_place.curriculum import (
    CurriculumManager,
    CurriculumPhase,
    default_curriculum,
)
from so101_pick_place.evaluation import load_evaluation_tasks
from so101_pick_place.sac import SACAgent, SACConfig
from so101_pick_place.training import TrainingConfig, train

ROOT = Path(__file__).parents[1]


def two_phase_curriculum() -> tuple[CurriculumPhase, ...]:
    return (
        CurriculumPhase(
            "easy",
            CurriculumConfig(stage_weights=(1, 0, 0)),
            "place",
            0.5,
            min_episodes=2,
            window=3,
        ),
        CurriculumPhase(
            "final",
            CurriculumConfig(stage_weights=(0, 0, 1)),
            None,
            None,
            min_episodes=2,
            window=3,
        ),
    )


def test_curriculum_promotes_on_rolling_success_and_round_trips() -> None:
    manager = CurriculumManager(two_phase_curriculum())
    assert manager.record("place", False) is None

    restored = CurriculumManager(two_phase_curriculum())
    restored.load_state_dict(manager.state_dict())
    transition = restored.record("place", True)

    assert transition is not None
    assert (transition.previous, transition.current) == ("easy", "final")
    assert transition.success_rate == 0.5
    assert restored.phase.name == "final"
    assert restored.phase_episodes == 0


def test_default_curriculum_ends_on_real_task_distribution() -> None:
    phases = default_curriculum()
    assert phases[0].reset.place_goal_distance_m == (0.0, 0.0)
    assert phases[0].reset.place_height_m[0] >= TaskConfig().lift_height_m
    assert phases[-1].name == "full"
    assert phases[-1].reset.stage_weights == (0, 0, 1)
    assert phases[-1].reset.full_random_task


def test_reset_difficulty_can_change_without_rebuilding_env() -> None:
    easy = CurriculumConfig(
        stage_weights=(1, 0, 0),
        place_goal_distance_m=(0.0, 0.006),
        grasp_goal_distance_m=(0.0, 0.006),
        full_goal_distance_m=(0.0, 0.006),
        full_start_blend=0.5,
        full_random_task=False,
    )
    env = PickAndPlaceEnv(curriculum=easy, observation_source="oracle", include_pixels=False)

    for stage in ("place", "grasp", "full"):
        _, info = env.reset(seed=9, options={"stage": stage})
        distance = np.linalg.norm(info["cube_position_true_m"][:2] - info["goal_xy_m"])
        assert distance <= 0.0061

    env.set_curriculum(CurriculumConfig(stage_weights=(0, 0, 1)))
    _, info = env.reset(seed=9)
    assert info["curriculum_stage"] == "full"
    env.close()


def test_training_checkpoint_restores_curriculum_state(tmp_path: Path) -> None:
    task = TaskConfig(episode_seconds=2 / 30)

    def environment() -> HistoryEnv:
        return HistoryEnv(
            NormalizedEnv(
                PickAndPlaceEnv(task=task, observation_source="oracle", include_pixels=False)
            ),
            2,
        )

    env, evaluation_env = environment(), environment()
    codec = PolicyCodec(task, env.unwrapped.control_config)
    config = TrainingConfig(
        total_steps=4,
        replay_capacity=8,
        batch_size=2,
        random_steps=2,
        update_after=2,
        checkpoint_interval=4,
        evaluation_interval=4,
        evaluation_task_count=1,
    )
    agent = SACAgent(
        state_dim=env.observation_space["state"].shape[0],
        config=SACConfig(hidden_dims=(8, 8)),
    )
    manager = CurriculumManager(two_phase_curriculum())
    checkpoint = train(
        env,
        evaluation_env,
        agent,
        codec,
        load_evaluation_tasks(ROOT / "configs/evaluation_tasks.json")[:1],
        tmp_path,
        config,
        curriculum=manager,
    )
    assert manager.phase_episodes == 2

    resumed_manager = CurriculumManager(two_phase_curriculum())
    resumed_agent = SACAgent(
        state_dim=env.observation_space["state"].shape[0],
        config=SACConfig(hidden_dims=(8, 8)),
    )
    train(
        env,
        evaluation_env,
        resumed_agent,
        codec,
        load_evaluation_tasks(ROOT / "configs/evaluation_tasks.json")[:1],
        tmp_path,
        replace(config, total_steps=6),
        resume=checkpoint,
        curriculum=resumed_manager,
    )
    assert resumed_manager.phase_episodes == 3
    env.close()
    evaluation_env.close()
