from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from agent.goal import GoalNormalizer
from agent.rlpd import RLPDAgent, RLPDConfig
from so101.goal_env import SO101_CONTROL, SO101_GOAL_SPEC, SO101_TASK
from so101.goal_policy import GoalJointPolicy


@pytest.mark.parametrize("observation_dim", [25, SO101_GOAL_SPEC.observation_dim])
def test_exported_actor_matches_learner_with_frozen_nontrivial_normalization(
    tmp_path, observation_dim
):
    spec = replace(SO101_GOAL_SPEC, observation_dim=observation_dim)
    config = RLPDConfig(hidden_dims=(16, 16), num_critics=2, utd_ratio=1)
    learner = RLPDAgent(spec.state_dim, 6, config)
    normalizer = GoalNormalizer(spec)
    rng = np.random.default_rng(3)
    normalizer.update(
        rng.normal(3, 2, (200, observation_dim)), rng.normal(0.2, 0.1, (200, 3)), np.ones(3)
    )
    payload = {
        "schema_version": 1,
        "format": "so101_goal_joint_actor",
        "training_step": 100,
        "actor": learner.actor.state_dict(),
        "normalizer": normalizer.state_dict(),
        "agent_config": asdict(config),
        "goal_spec": asdict(spec),
        "reward_config": {"command_change_weight": 0.05 if observation_dim == 37 else 0.0},
        "control_config": asdict(SO101_CONTROL),
        "task_config": asdict(SO101_TASK),
    }
    path = tmp_path / "actor.pt"
    torch.save(payload, path)
    policy = GoalJointPolicy.load(path)
    assert policy.command_change_weight == (0.05 if observation_dim == 37 else 0.0)
    for _ in range(10):
        observation = {
            "observation": rng.normal(3, 2, observation_dim).astype(np.float32),
            "desired_goal": rng.normal(0.2, 0.1, 3).astype(np.float32),
        }
        np.testing.assert_allclose(
            policy.action(observation),
            learner.act(normalizer.state(observation), deterministic=True),
            atol=1e-7,
        )
    observation["observation"][0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        policy.action(observation)
    payload["goal_spec"] = dict(payload["goal_spec"], action_dim=4)
    with pytest.raises(ValueError, match="contract"):
        GoalJointPolicy(payload)
