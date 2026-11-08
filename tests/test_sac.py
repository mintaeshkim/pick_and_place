from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from pick_and_place.sac import SACAgent, SACConfig
from pick_and_place.so101 import HistoryEnv, NormalizedEnv, PickAndPlaceEnv, PolicyCodec
from pick_and_place.so101.config import TaskConfig
from pick_and_place.so101.curriculum import CurriculumManager
from pick_and_place.so101.evaluation import load_evaluation_tasks
from pick_and_place.so101.history import HistoryEncoder
from pick_and_place.so101.policy import SACPolicy, export_policy
from pick_and_place.so101.replay import EpisodeTransition, ReplayBuffer, add_episode_with_hindsight
from pick_and_place.so101.training import TrainingConfig, train

ROOT = Path(__file__).parents[1]


def test_history_encoder_orders_observations_then_actions() -> None:
    encoder = HistoryEncoder(3)
    first = np.arange(22, dtype=np.float32)
    action = np.arange(4, dtype=np.float32)

    initial = encoder.reset(first)
    updated = encoder.append(first + 1, action)

    assert initial.shape == (68,)
    np.testing.assert_allclose(initial[:19], first[:19])
    np.testing.assert_allclose(updated[38:57], (first + 1)[:19])
    np.testing.assert_allclose(updated[57:61], 0)
    np.testing.assert_allclose(updated[61:65], action)
    np.testing.assert_allclose(updated[-3:], (first + 1)[-3:])


def test_replay_round_trip_and_sample() -> None:
    replay = ReplayBuffer(3, 2, 8, seed=1)
    for index in range(6):
        replay.add(
            np.full(3, index),
            np.full(2, -index),
            float(index),
            np.full(3, index + 1),
            index == 5,
        )
    restored = ReplayBuffer(3, 2, 8, seed=2)
    restored.load_state_dict(replay.state_dict())

    batch = restored.sample(4, torch.device("cpu"))
    assert restored.size == 6
    assert batch["state"].shape == (4, 3)
    assert batch["terminated"].shape == (4, 1)


def test_future_her_relabels_goal_and_reward() -> None:
    replay = ReplayBuffer(6, 2, 8, seed=0)
    achieved = np.array([0.2, 0.1, 0.08], dtype=np.float32)
    transition = EpisodeTransition(
        np.zeros(6),
        np.ones(2),
        -1.0,
        np.zeros(6),
        False,
        achieved,
    )

    count = add_episode_with_hindsight(
        replay,
        [transition],
        future_k=1,
        rng=np.random.default_rng(0),
        normalize_goal=lambda goal: goal,
        compute_reward=lambda achieved_goal, goal: float(
            -1.0 if np.linalg.norm(achieved_goal - goal) > 0.03 else 0.0
        ),
    )
    stored = replay.state_dict()

    assert count == 1
    assert replay.size == 2
    assert stored["rewards"][:, 0].tolist() == [-1.0, 0.0]
    np.testing.assert_allclose(stored["states"][1, -3:], achieved)
    np.testing.assert_allclose(stored["next_states"][1, -3:], achieved)


def test_sac_update_and_policy_artifact(tmp_path: Path) -> None:
    torch.manual_seed(0)
    config = SACConfig(hidden_dims=(32, 32))
    agent = SACAgent(state_dim=68, action_dim=4, config=config)
    replay = ReplayBuffer(68, 4, 64, seed=0)
    rng = np.random.default_rng(0)
    for _ in range(32):
        replay.add(
            rng.uniform(-1, 1, 68),
            rng.uniform(-1, 1, 4),
            float(rng.integers(2)),
            rng.uniform(-1, 1, 68),
            bool(rng.integers(2)),
        )
    before = [parameter.detach().clone() for parameter in agent.actor.parameters()]

    metrics = agent.update(replay.sample(16, agent.device))

    assert all(np.isfinite(value) for value in metrics.values())
    assert any(not torch.equal(old, new) for old, new in zip(before, agent.actor.parameters()))
    artifact = tmp_path / "policy.pt"
    export_policy(agent, artifact, PolicyCodec(), history_length=3)
    policy = SACPolicy.load(artifact)
    env = PickAndPlaceEnv(observation_source="oracle", include_pixels=False)
    observation, _ = env.reset(seed=0)
    action = policy.action(observation["state"])
    assert action.as_vector().shape == (4,)
    assert np.all(np.isfinite(action.as_vector()))
    env.close()


def test_short_online_training_and_resume(tmp_path: Path) -> None:
    task = TaskConfig(episode_seconds=2 / 30)

    def environment() -> HistoryEnv:
        return HistoryEnv(
            NormalizedEnv(
                PickAndPlaceEnv(
                    task=task,
                    observation_source="oracle",
                    include_pixels=False,
                )
            ),
            2,
        )

    env, evaluation_env = environment(), environment()
    codec = PolicyCodec(task, env.unwrapped.control_config)
    tasks = load_evaluation_tasks(ROOT / "configs/evaluation_tasks.json")[:1]
    agent = SACAgent(
        state_dim=env.observation_space["state"].shape[0],
        action_dim=env.action_space.shape[0],
        config=SACConfig(hidden_dims=(16, 16)),
    )
    config = TrainingConfig(
        total_steps=12,
        replay_capacity=32,
        batch_size=4,
        random_steps=4,
        update_after=4,
        checkpoint_interval=6,
        evaluation_interval=6,
        evaluation_task_count=1,
    )
    curriculum = CurriculumManager()
    checkpoint = train(
        env, evaluation_env, agent, codec, tasks, tmp_path, config, curriculum=curriculum
    )
    assert checkpoint.is_file()
    assert (tmp_path / "progress.csv").is_file()
    progress_header = (tmp_path / "progress.csv").read_text().splitlines()[0]
    assert "lifted_with_contact" in progress_header
    assert "contact_airborne_steps" in progress_header
    assert (tmp_path / "policy_000000012.pt").is_file()

    resumed_agent = SACAgent(
        state_dim=env.observation_space["state"].shape[0],
        action_dim=env.action_space.shape[0],
        config=SACConfig(hidden_dims=(16, 16)),
    )
    resumed_curriculum = CurriculumManager()
    resumed = train(
        env,
        evaluation_env,
        resumed_agent,
        codec,
        tasks,
        tmp_path,
        replace(config, total_steps=16),
        checkpoint,
        curriculum=resumed_curriculum,
    )
    assert resumed.name == "checkpoint_000000016.pt"
    assert resumed_curriculum.phase_episodes == curriculum.phase_episodes + 2
    env.close()
    evaluation_env.close()
