import csv
import json
import time
from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from agent import training
from agent.goal import GoalSpec
from agent.replay import FutureGoalReplayBuffer, GoalEpisode
from agent.rlpd import EnsembleCritic, RLPDAgent, RLPDConfig
from agent.training import (
    GoalTrainingConfig,
    TeacherRegularization,
    sample_goal_batch,
    train_goal_agent,
)
from envs.so101_vision.observation import PROPRIO_DIM
from envs.so101_vision.policy import VisionActor


def test_batched_critics_match_independent_layernorm_networks() -> None:
    torch.manual_seed(0)
    critic = EnsembleCritic(4, 2, (8, 5), count=3)
    state, action = torch.randn(7, 4), torch.randn(7, 2)
    expected = []
    for index in range(3):
        value = torch.cat((state, action), dim=-1)
        for layer in critic.layers:
            value = F.linear(value, layer.weight[index].T, layer.bias[index, 0])
            if layer.scale is not None:
                value = F.layer_norm(
                    value, (value.shape[-1],), layer.scale[index, 0], layer.offset[index, 0]
                ).relu()
        expected.append(value)
    expected = torch.stack(expected)
    torch.testing.assert_close(critic(state, action), expected)
    indices = torch.tensor([2, 0])
    actual = critic(state, action, indices)
    torch.testing.assert_close(actual, expected[indices])
    actual.sum().backward()
    assert torch.count_nonzero(critic.layers[0].weight.grad[1]) == 0
    torch.testing.assert_close(critic.layers[-1].bias.grad[:, 0, 0], torch.tensor([7.0, 0.0, 7.0]))


def test_rlpd_updates_critic_20_times_actor_and_temperature_once() -> None:
    torch.manual_seed(0)
    config = RLPDConfig(hidden_dims=(16, 16), num_critics=4, utd_ratio=20)
    agent = RLPDAgent(5, 2, config)
    batch = {
        "state": torch.randn(20 * 8, 5),
        "next_state": torch.randn(20 * 8, 5),
        "action": torch.rand(20 * 8, 2) * 2 - 1,
        "reward": -torch.ones(20 * 8, 1),
        "terminated": torch.zeros(20 * 8, 1),
    }
    metrics = agent.update(batch)
    assert all(np.isfinite(value) for value in metrics.values())
    assert (agent.critic_updates, agent.actor_updates) == (20, 1)
    assert {s["step"].item() for s in agent.critic_optimizer.state.values()} == {20}
    assert {s["step"].item() for s in agent.actor_optimizer.state.values()} == {1}
    assert agent.alpha_optimizer.state[agent.log_alpha]["step"].item() == 1
    with torch.no_grad():
        q = agent.critic(batch["state"], batch["action"])
        torch.testing.assert_close(agent._policy_q(batch["state"], batch["action"]), q.mean(0))


def test_target_uses_random_subset_minimum_entropy_and_terminal_mask(monkeypatch) -> None:
    class ConstantCritics(nn.Module):
        def forward(self, state, action, indices):
            assert indices.tolist() == [2, 0]
            values = torch.tensor([-3.0, 8.0, 7.0])[indices]
            return values[:, None, None].expand(-1, len(state), 1)

    agent = RLPDAgent(3, 1, RLPDConfig(hidden_dims=(8,), num_critics=3, gamma=0.5))
    agent.target_critic = ConstantCritics()
    monkeypatch.setattr(torch, "randperm", lambda *args, **kwargs: torch.tensor([2, 0, 1]))
    monkeypatch.setattr(
        agent.actor, "sample", lambda state: (torch.zeros(3, 1), torch.full((3, 1), 2.0))
    )
    target, _ = agent._critic_target(
        {
            "next_state": torch.zeros(3, 3),
            "reward": torch.tensor([[-1.0], [0.0], [-1.0]]),
            "terminated": torch.tensor([[1.0], [0.0], [1.0]]),
        }
    )
    torch.testing.assert_close(target, torch.tensor([[-1.0], [-1.7], [-1.0]]))


def episode(tag: float, goal: float, horizon: int = 4) -> GoalEpisode:
    return GoalEpisode(
        np.full((horizon + 1, 2), tag, np.float32),
        np.full((horizon + 1, 1), goal, np.float32),
        np.array([99.0], np.float32),
        np.full((horizon, 1), tag / 10, np.float32),
        np.zeros(horizon, np.float32),
    )


def test_every_utd_minibatch_is_half_demo_and_her_is_applied_to_both_sources() -> None:
    replay = FutureGoalReplayBuffer(2, 1, 1, 4, 4, seed=0)
    demos = FutureGoalReplayBuffer(2, 1, 1, 4, 4, seed=1)
    replay.add_episode(episode(2, 10))
    demos.add_episode(episode(-2, 20))
    replay.future_probability = demos.future_probability = 1.0
    batch = sample_goal_batch(replay, demos, 8, 0.5, 20, torch.device("cpu"))
    states = batch["state"].reshape(20, 8, 3)
    assert ((states[:, :, 0] > 0).sum(dim=1) == 4).all()
    assert (batch["reward"] == 0).all()
    assert (batch["state"][:, -1] != 99).all()
    torch.testing.assert_close(batch["state"][:, -1], batch["next_state"][:, -1])
    torch.testing.assert_close(batch["action"][:, 0], batch["state"][:, 0] / 10)


def test_demo_and_online_costs_survive_her_in_each_utd_minibatch():
    replay = FutureGoalReplayBuffer(2, 1, 1, 4, 4, seed=0)
    demos = FutureGoalReplayBuffer(2, 1, 1, 4, 4, seed=1)
    replay.add_episode(replace(episode(2, 10), reward_offsets=np.full(4, -0.125)))
    demos.add_episode(replace(episode(-2, 20), reward_offsets=np.full(4, -0.25)))
    replay.future_probability = demos.future_probability = 1
    batch = sample_goal_batch(replay, demos, 8, 0.5, 20, torch.device("cpu"))
    expected = torch.tensor([-0.125] * 4 + [-0.25] * 4).expand(20, 8)
    torch.testing.assert_close(batch["reward"].reshape(20, 8), expected)


def test_placement_replay_samples_only_recorded_steps_and_terminal_rewards():
    options = {"future_k": 0, "terminal_success": True}
    replay = FutureGoalReplayBuffer(2, 1, 1, 4, 8, **options)
    short = replace(
        episode(2, 99, horizon=2),
        terminated=np.array([0, 1]),
        reward_offsets=np.full(2, -0.125),
    )
    replay.add_episode(short)
    replay.add_episode(episode(-2, 99))
    assert replay.size == 6
    restored = FutureGoalReplayBuffer(2, 1, 1, 4, 8, **options)
    restored.load_state_dict(replay.state_dict())
    batch = replay.sample(256, torch.device("cpu"))
    for key, value in restored.sample(256, torch.device("cpu")).items():
        torch.testing.assert_close(value, batch[key])
    assert (batch["state"][:, 0].abs() == 2).all()
    assert (batch["state"][:, -1] == 99).all()
    assert batch["terminated"].any()
    offset = -0.125 * (batch["state"][:, :1] > 0)
    torch.testing.assert_close(batch["reward"], batch["terminated"] - 1.0 + offset)
    restored.add_episode(episode(3, 99, horizon=1))
    assert restored.size == 5


@pytest.mark.parametrize("storage", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_device_replay_matches_host_through_overwrite_and_checkpoint(storage):
    shapes = {"rgb": ((2, 3), np.uint8), "depth": ((1,), np.int16), "proprio": ((1,), np.float32)}
    options = {"actor_shapes": shapes, "future_k": 0, "terminal_success": True, "seed": 19}
    host = FutureGoalReplayBuffer(2, 1, 1, 4, 8, **options)
    resident = FutureGoalReplayBuffer(2, 1, 1, 4, 8, storage_device=storage, **options)

    def add(buffer, tag, length):
        frames = {
            k: np.arange((length + 1) * np.prod(shape), dtype=dtype).reshape(length + 1, *shape)
            + tag
            for k, (shape, dtype) in shapes.items()
        }
        buffer.add_episode(
            replace(
                episode(tag, tag, length),
                terminated=np.arange(length) == length - 1,
                reward_offsets=np.full(length, -0.05 * tag),
                actor_observations=frames,
            )
        )

    add(host, 1, 4)
    add(host, 2, 2)
    resident.load_state_dict(host.state_dict())
    for buffer in (host, resident):
        add(buffer, 3, 1)
    restored = FutureGoalReplayBuffer(2, 1, 1, 4, 8, **options)
    saved = resident.state_dict()
    assert [len(a["rgb"]) for a in saved["actor_observations"]] == [2, 3]
    restored.load_state_dict(saved)
    assert all(t.device.type == storage for t in resident.device_columns.values())
    assert resident.actor_observations == []
    for _ in range(2):
        expected = host.sample(32, torch.device("cpu"))
        for buffer, target in ((resident, storage), (restored, "cpu")):
            batch = buffer.sample(32, torch.device(target))
            assert batch.keys() == expected.keys()
            for key, value in batch.items():
                assert value.device.type == target
                torch.testing.assert_close(value.cpu(), expected[key], rtol=0, atol=0)


class TinyGoalEnv(gym.Env):
    def __init__(self):
        self.update_trace = []
        self.agent = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return self.observation(), {}

    def observation(self):
        return {
            "observation": np.array([self.steps, 0], np.float32),
            "achieved_goal": np.array([self.steps / 10], np.float32),
            "desired_goal": np.array([1.0], np.float32),
        }

    def step(self, action):
        self.update_trace.append(self.agent.actor_updates if self.agent is not None else 0)
        self.steps += 1
        return self.observation(), -1.0, False, self.steps == 4, {"is_success": False}


@pytest.mark.parametrize("include_lift", [True, False])
def test_best_checkpoint_uses_lift_to_break_placement_ties_across_resume(
    tmp_path, monkeypatch, include_lift
):
    scores = iter([(0.8, 0.9), (0.8, 0.95), (0.8, 0.93), (0.79, 1.0), (0.8, 0.95), (0.8, 0.96)])
    saved_steps = []
    save = training._save_checkpoint

    def record_checkpoint(path, *args, **kwargs):
        save(path, *args, **kwargs)
        if path.name == "best_checkpoint.pt":
            saved_steps.append(torch.load(path, weights_only=False)["step"])

    def evaluate(*args, **kwargs):
        placement, lift = next(scores)
        result = {"episodes": 1, "success_rate": placement}
        if include_lift:
            result["lift_success_rate"] = lift
        return result

    monkeypatch.setattr(training, "_save_checkpoint", record_checkpoint)
    monkeypatch.setattr(training, "evaluate_goal_env", evaluate)
    spec = GoalSpec(observation_dim=2, goal_dim=1, action_dim=1, horizon=4)
    config = GoalTrainingConfig(
        total_steps=16,
        replay_capacity=32,
        batch_size=2,
        random_steps=24,
        update_after=24,
        checkpoint_interval=4,
        evaluation_interval=4,
        evaluation_episodes=1,
    )
    agent = RLPDAgent(3, 1, RLPDConfig(hidden_dims=(8,), num_critics=2, utd_ratio=1))
    checkpoint = train_goal_agent(
        TinyGoalEnv(), TinyGoalEnv(), agent, spec, tmp_path, config, demonstrations=[episode(-2, 0)]
    )
    assert saved_steps == ([4, 8] if include_lift else [4])
    train_goal_agent(
        TinyGoalEnv(),
        TinyGoalEnv(),
        agent,
        spec,
        tmp_path,
        replace(config, total_steps=24),
        resume=checkpoint,
        demonstrations=[episode(-2, 0)],
    )
    assert saved_steps == ([4, 8, 24] if include_lift else [4])
    best = json.loads((tmp_path / "best_evaluation.json").read_text())
    assert best["step"] == saved_steps[-1]
    assert best["success_rate"] == 0.8
    if include_lift:
        assert best["lift_success_rate"] == 0.96


@pytest.mark.parametrize("visual", [False, True])
def test_parallel_rlpd_keeps_episode_boundaries_and_updates_per_transition(tmp_path, visual):
    rgb_shape = (2, 3, 16, 16)

    class PlacementEnv(TinyGoalEnv):
        action_space = gym.spaces.Box(-1, 1, (1,), np.float32)
        observation_space = gym.spaces.Dict(
            {
                "observation": gym.spaces.Box(-np.inf, np.inf, (2,), np.float32),
                "achieved_goal": gym.spaces.Box(-np.inf, np.inf, (1,), np.float32),
                "desired_goal": gym.spaces.Box(-np.inf, np.inf, (1,), np.float32),
            }
        )
        if visual:
            observation_space["actor"] = gym.spaces.Dict(
                {
                    "rgb": gym.spaces.Box(0, 255, rgb_shape, np.uint8),
                    "proprio": gym.spaces.Box(-1, 1, (PROPRIO_DIM,), np.float32),
                }
            )

        def reset(self, seed=None, options=None):
            self.episode_seed = seed
            return super().reset(seed=seed, options=options)

        def observation(self):
            obs = super().observation()
            obs["observation"][1] = self.episode_seed
            if visual:
                obs["actor"] = {
                    "rgb": np.full(rgb_shape, (self.episode_seed + self.steps) % 256, np.uint8),
                    "proprio": np.full(PROPRIO_DIM, self.steps / 4, np.float32),
                }
            return obs

        def step(self, action):
            obs, _, _, _, _ = super().step(action)
            done = self.steps == 2 + self.episode_seed % 2
            return obs, float(done) - 1, done, False, {"is_success": done}

    spec = GoalSpec(observation_dim=2, goal_dim=1, action_dim=1, horizon=4, terminal_success=True)
    agent_config = RLPDConfig(hidden_dims=(8,), num_critics=2, utd_ratio=4)
    actor = VisionActor(1, agent_config) if visual else None
    agent = RLPDAgent(3, 1, agent_config, actor=actor)
    config = GoalTrainingConfig(
        total_steps=11,
        replay_capacity=32,
        future_k=0,
        batch_size=2,
        random_steps=4,
        update_after=4,
        checkpoint_interval=4,
        evaluation_interval=4,
        evaluation_episodes=2,
    )
    demo, teacher = episode(-2, 0), None
    if visual:
        demo = replace(
            demo,
            actor_observations={
                "rgb": np.zeros((5, *rgb_shape), np.uint8),
                "proprio": np.zeros((5, PROPRIO_DIM), np.float32),
            },
        )
        teacher = TeacherRegularization(lambda states: torch.zeros_like(states[:, :1]), 0.2)
    env = gym.vector.SyncVectorEnv([PlacementEnv] * 2, autoreset_mode="Disabled", copy=False)
    try:
        checkpoint = train_goal_agent(
            env,
            PlacementEnv(),
            agent,
            spec,
            tmp_path,
            config,
            demonstrations=[demo],
            teacher=teacher,
            started_at_unix_s=time.time() if visual else None,
        )
    finally:
        env.close()

    payload = torch.load(checkpoint, weights_only=False)
    assert payload["step"] == 11
    replay = payload["replay"]
    assert replay["terminated"].sum() == 4
    assert (agent.critic_updates, agent.actor_updates) == (28, 7)
    np.testing.assert_array_equal(replay["lengths"], [2, 3, 2, 2, 2])
    for index, length in enumerate(replay["lengths"]):
        states = replay["observations"][index, : length + 1]
        np.testing.assert_array_equal(states[:, 0], np.arange(length + 1))
        assert np.all(states[:, 1] == states[0, 1])
        if visual:
            frames = replay["actor_observations"][index]
            np.testing.assert_array_equal(frames["rgb"][:, 0, 0, 0, 0], states.sum(axis=1))
            np.testing.assert_array_equal(frames["proprio"][:, 0], states[:, 0] / 4)
    if teacher is not None:
        with (tmp_path / "evaluation_time.csv").open() as file:
            times = list(csv.DictReader(file))
        assert int(times[-1]["step"]) == 11
        assert 0 < float(times[0]["elapsed_seconds"]) < float(times[-1]["elapsed_seconds"])
        assert float(times[-1]["transitions_per_second"]) == pytest.approx(
            11 / float(times[-1]["elapsed_seconds"])
        )
        step, weight, _ = (tmp_path / "teacher.csv").read_text().splitlines()[-1].split(",")
        assert int(step) == 11 and float(weight) == pytest.approx(0.2)


def test_training_records_nonzero_control_costs_in_replay_and_checkpoint(tmp_path):
    class PenalizedEnv(TinyGoalEnv):
        def step(self, action):
            obs, reward, terminated, truncated, info = super().step(action)
            return obs, reward - 0.25, terminated, truncated, dict(info, reward_offset=-0.25)

    spec = GoalSpec(observation_dim=2, goal_dim=1, action_dim=1, horizon=4)
    agent = RLPDAgent(3, 1, RLPDConfig(hidden_dims=(8,), num_critics=2, utd_ratio=1))
    config = GoalTrainingConfig(
        total_steps=8,
        replay_capacity=16,
        batch_size=4,
        random_steps=4,
        update_after=4,
        checkpoint_interval=4,
        evaluation_interval=4,
        evaluation_episodes=1,
    )
    checkpoint = train_goal_agent(
        PenalizedEnv(),
        PenalizedEnv(),
        agent,
        spec,
        tmp_path,
        config,
        demonstrations=[replace(episode(-2, 0), reward_offsets=np.full(4, -0.125))],
    )
    payload = torch.load(checkpoint, weights_only=False)
    np.testing.assert_array_equal(payload["replay"]["reward_offsets"], np.full((2, 4, 1), -0.25))
    assert agent.actor_updates == 4


def test_online_updates_happen_during_rollout_and_resume_restores_sampling(tmp_path: Path) -> None:
    spec = GoalSpec(observation_dim=2, goal_dim=1, action_dim=1, horizon=4)
    agent_config = RLPDConfig(hidden_dims=(8,), num_critics=3, utd_ratio=3)
    config = GoalTrainingConfig(
        total_steps=8,
        replay_capacity=16,
        batch_size=4,
        random_steps=4,
        update_after=4,
        checkpoint_interval=4,
        evaluation_interval=4,
        evaluation_episodes=1,
    )
    demo = episode(-2, 0)
    torch.manual_seed(0)
    agent = RLPDAgent(3, 1, agent_config)
    env, evaluation = TinyGoalEnv(), TinyGoalEnv()
    env.agent = agent
    checkpoint = train_goal_agent(
        env, evaluation, agent, spec, tmp_path / "resumed", config, demonstrations=[demo]
    )
    assert env.update_trace == [0, 0, 0, 0, 0, 1, 2, 3]
    assert (agent.critic_updates, agent.actor_updates) == (12, 4)
    assert not list((tmp_path / "resumed").glob("*pretraining*"))
    warmup = torch.load(checkpoint.parent / "best_checkpoint.pt", weights_only=False)
    assert warmup["step"] == 4
    assert not warmup["agent"]["actor_optimizer"]["state"]
    assert not warmup["agent"]["critic_optimizer"]["state"]

    resumed_agent = RLPDAgent(3, 1, agent_config)
    train_goal_agent(
        TinyGoalEnv(),
        TinyGoalEnv(),
        resumed_agent,
        spec,
        checkpoint.parent,
        replace(config, total_steps=12),
        resume=checkpoint,
        demonstrations=[demo],
    )
    torch.manual_seed(0)
    continuous_agent = RLPDAgent(3, 1, agent_config)
    train_goal_agent(
        TinyGoalEnv(),
        TinyGoalEnv(),
        continuous_agent,
        spec,
        tmp_path / "continuous",
        replace(config, total_steps=12),
        demonstrations=[demo],
    )
    assert (resumed_agent.critic_updates, resumed_agent.actor_updates) == (24, 8)
    for part in ("actor", "critic", "target_critic"):
        for key, value in getattr(resumed_agent, part).state_dict().items():
            torch.testing.assert_close(
                value, getattr(continuous_agent, part).state_dict()[key], rtol=0, atol=0
            )
    torch.testing.assert_close(resumed_agent.log_alpha, continuous_agent.log_alpha, rtol=0, atol=0)
