import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from agent.goal import GoalNormalizer, GoalSpec
from agent.replay import GoalEpisode
from agent.sac import SACAgent, SACConfig
from agent.training import GoalTrainingConfig, train_goal_agent
from so101.warm_start import evaluate_bc


class LiftEnv(gym.Env):
    """A goal can be reached without a sustained grasp."""

    def __init__(self, contact_steps: int = 0):
        self.task = SimpleNamespace(fps=25)
        self.contact_steps = contact_steps
        self.observation = {
            "observation": np.zeros(2, np.float32),
            "achieved_goal": np.zeros(1, np.float32),
            "desired_goal": np.zeros(1, np.float32),
        }

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return self.observation, {}

    def step(self, action):
        self.steps += 1
        return (
            self.observation,
            0.0,
            False,
            self.steps == 6,
            {
                "cube_gripper_contact": self.steps <= self.contact_steps,
                "cube_position_true_m": np.array([0.2, 0.0, 0.1]),
                "goal_distance_m": 0.0,
                "is_success": True,
            },
        )


def test_bc_learns_variance_and_finite_endpoint_means() -> None:
    torch.manual_seed(0)
    agent = SACAgent(2, 2, SACConfig(hidden_dims=(16, 16)))
    state = torch.zeros(32, 2)
    batch = {"state": state, "action": torch.tensor([[0.25, 1.0]]).repeat(32, 1)}
    with torch.no_grad():
        initial_log_std = agent.actor(state)[1].mean().item()
    for _ in range(2400):
        loss = agent.behavior_clone(batch)
    with torch.no_grad():
        mean, log_std = agent.actor(state)
        sampled_action, logp = agent.actor.sample(state)

    assert np.isfinite(loss) and torch.isfinite(logp).all()
    assert log_std.mean() < initial_log_std - 1
    assert mean.abs().max() < 6
    torch.testing.assert_close(mean.tanh()[0], batch["action"][0], atol=0.02, rtol=0)
    assert (sampled_action - batch["action"]).square().mean() < 0.01


@pytest.mark.parametrize("contact_steps,passed", [(0, False), (1, False), (6, True)])
def test_bc_validation_requires_sustained_contact_not_goal_distance(contact_steps, passed) -> None:
    spec = GoalSpec(observation_dim=2, goal_dim=1, action_dim=1, horizon=6)
    agent = SACAgent(3, 1, SACConfig(hidden_dims=(8,)))
    report = evaluate_bc(
        LiftEnv(contact_steps), agent, GoalNormalizer(spec), episodes=1, min_lift_rate=1.0
    )

    assert report["passed"] == passed
    for mode in ("deterministic", "stochastic"):
        result = report["results"][f"heldout_{mode}"]
        assert result["success_rate"] == 1.0
        assert result["lift_rate"] == float(passed)


@pytest.mark.parametrize("passed", [False, True])
def test_critic_cannot_start_before_bc_validation(tmp_path: Path, passed: bool) -> None:
    spec = GoalSpec(observation_dim=2, goal_dim=1, action_dim=1, horizon=6)
    env = LiftEnv()
    agent = SACAgent(3, 1, SACConfig(hidden_dims=(8,)))
    episode = GoalEpisode(
        np.zeros((7, 2), np.float32),
        np.zeros((7, 1), np.float32),
        np.zeros(1, np.float32),
        np.zeros((6, 1), np.float32),
        np.zeros(6, np.float32),
    )
    config = GoalTrainingConfig(
        total_steps=6,
        replay_capacity=6,
        batch_size=2,
        evaluation_episodes=1,
        bc_updates=2,
        demo_her_updates=2,
    )
    calls = []

    def validate_bc(agent, normalizer):
        assert not agent.critic_optimizer.state
        assert (tmp_path / "bc_checkpoint.pt").is_file()
        calls.append("validated")
        return {"passed": passed}

    arguments = (env, env, agent, spec, tmp_path, config)
    if passed:
        train_goal_agent(*arguments, demonstrations=[episode], validate_bc=validate_bc)
        steps = [state["step"].item() for state in agent.critic_optimizer.state.values()]
        assert steps and set(steps) == {2}
        assert (tmp_path / "demo_her_checkpoint.pt").is_file()
    else:
        with pytest.raises(RuntimeError, match="critic and online training were not started"):
            train_goal_agent(*arguments, demonstrations=[episode], validate_bc=validate_bc)
        assert not agent.critic_optimizer.state
        assert not (tmp_path / "demo_her_checkpoint.pt").exists()
        assert not (tmp_path / "progress.csv").exists()
        report = json.loads((tmp_path / "pretraining.json").read_text())
        assert report["stage"] == "bc_validation_failed"
        with pytest.raises(ValueError, match="BC validation cannot be skipped"):
            train_goal_agent(
                env,
                env,
                agent,
                spec,
                tmp_path,
                replace(config, bc_updates=0, demo_her_updates=0),
                resume=tmp_path / "bc_checkpoint.pt",
            )
    assert calls == ["validated"]


def test_demo_her_cannot_skip_bc_validation(tmp_path: Path) -> None:
    spec = GoalSpec(observation_dim=2, goal_dim=1, action_dim=1, horizon=6)
    env = LiftEnv()
    agent = SACAgent(3, 1, SACConfig(hidden_dims=(8,)))
    episode = GoalEpisode(
        np.zeros((7, 2), np.float32),
        np.zeros((7, 1), np.float32),
        np.zeros(1, np.float32),
        np.zeros((6, 1), np.float32),
        np.zeros(6, np.float32),
    )
    config = GoalTrainingConfig(total_steps=6, demo_her_updates=1)
    with pytest.raises(ValueError, match="grasp/lift validation first"):
        train_goal_agent(env, env, agent, spec, tmp_path, config, demonstrations=[episode])
    assert not agent.critic_optimizer.state
