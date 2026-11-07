from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from so101_pick_place import HistoryEnv, NormalizedEnv, PickAndPlaceEnv, PolicyCodec
from so101_pick_place.config import TaskConfig
from so101_pick_place.evaluation import load_evaluation_tasks
from so101_pick_place.history import HistoryEncoder
from so101_pick_place.replay import ReplayBuffer, sample_mixed
from so101_pick_place.sac import SACAgent, SACConfig, SACPolicy
from so101_pick_place.training import TrainingConfig, train

ROOT = Path(__file__).parents[1]


def test_history_encoder_orders_observations_then_actions() -> None:
    encoder = HistoryEncoder(3)
    first = np.arange(13, dtype=np.float32)
    action = np.arange(6, dtype=np.float32)

    initial = encoder.reset(first)
    updated = encoder.append(first + 1, action)

    assert initial.shape == (51,)
    np.testing.assert_allclose(initial[:13], first)
    np.testing.assert_allclose(updated[26:39], first + 1)
    np.testing.assert_allclose(updated[-6:], action)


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


def test_mixed_replay_oversamples_success_transitions() -> None:
    replay = ReplayBuffer(3, 2, 16, seed=0)
    success_replay = ReplayBuffer(3, 2, 8, seed=1)
    for index in range(8):
        replay.add(np.full(3, index), np.zeros(2), 0, np.full(3, index + 1), False)
    for index in range(3):
        success_replay.add(np.full(3, index), np.ones(2), 1, np.full(3, index + 1), True)

    batch = sample_mixed(replay, success_replay, 10, 0.3, torch.device("cpu"))

    assert batch["state"].shape == (10, 3)
    assert batch["reward"].sum().item() == 3


def test_sac_update_and_policy_artifact(tmp_path: Path) -> None:
    torch.manual_seed(0)
    config = SACConfig(hidden_dims=(32, 32))
    agent = SACAgent(state_dim=51, config=config)
    replay = ReplayBuffer(51, 6, 64, seed=0)
    rng = np.random.default_rng(0)
    for _ in range(32):
        replay.add(
            rng.uniform(-1, 1, 51),
            rng.uniform(-1, 1, 6),
            float(rng.integers(2)),
            rng.uniform(-1, 1, 51),
            bool(rng.integers(2)),
        )
    before = [parameter.detach().clone() for parameter in agent.actor.parameters()]

    metrics = agent.update(replay.sample(16, agent.device))

    assert all(np.isfinite(value) for value in metrics.values())
    assert any(not torch.equal(old, new) for old, new in zip(before, agent.actor.parameters()))
    artifact = tmp_path / "policy.pt"
    agent.export_policy(artifact, PolicyCodec(), history_length=3)
    policy = SACPolicy.load(artifact)
    action = policy.action(np.zeros(13, dtype=np.float32))
    assert action.as_vector().shape == (6,)
    assert np.all(np.isfinite(action.as_vector()))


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
    checkpoint = train(env, evaluation_env, agent, codec, tasks, tmp_path, config)
    assert checkpoint.is_file()
    assert (tmp_path / "progress.csv").is_file()
    assert (tmp_path / "policy_000000012.pt").is_file()

    resumed_agent = SACAgent(
        state_dim=env.observation_space["state"].shape[0],
        config=SACConfig(hidden_dims=(16, 16)),
    )
    resumed = train(
        env,
        evaluation_env,
        resumed_agent,
        codec,
        tasks,
        tmp_path,
        replace(config, total_steps=16),
        checkpoint,
    )
    assert resumed.name == "checkpoint_000000016.pt"
    env.close()
    evaluation_env.close()
