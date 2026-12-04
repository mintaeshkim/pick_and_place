import json
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from config import PHASE_GOAL_SPEC, SO101_GOAL_SPEC, STATE_PHASES, RLPDConfig
from rl.policy import GoalJointPolicy, GoalNormalizer, export_teacher
from rl.rlpd import RLPDAgent
from task.env import ARCHIVED_TASK, SO101_CONTROL, SO101_TASK


@pytest.mark.parametrize(("phase", "linked"), [(False, False), (True, False), (False, True)])
def test_exported_actor_matches_learner_with_frozen_nontrivial_normalization(
    tmp_path, phase, linked
):
    spec = PHASE_GOAL_SPEC if phase else SO101_GOAL_SPEC
    control = replace(SO101_CONTROL, link_wrist_to_pan=linked)
    task = replace(ARCHIVED_TASK if phase else SO101_TASK, home_wrist_roll_deg=-90 if linked else 0)
    spec = replace(spec, action_dim=control.action_dim)
    observation_dim = spec.observation_dim
    config = RLPDConfig(hidden_dims=(16, 16), num_critics=2, utd_ratio=1)
    learner = RLPDAgent(spec.state_dim, spec.action_dim, config)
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
        "reward_config": {"command_change_weight": 0.05},
        "control_config": asdict(control),
        "task_config": asdict(task),
    }
    if phase:
        payload["state_phase_order"] = list(STATE_PHASES)
    path = tmp_path / "actor.pt"
    (tmp_path / "run_config.json").write_text(
        json.dumps(
            {
                k: v
                for k, v in {
                    **payload,
                    "actuator_parameters": {},
                    "action_mode": control.joint_action_mode,
                }.items()
                if k not in ("actor", "normalizer")
            }
        )
    )
    ckpt = tmp_path / "best_checkpoint.pt"
    torch.save(
        {
            "stage": "online",
            "step": 100,
            "agent_type": "RLPDAgent",
            "agent": {"actor": payload["actor"]},
            "agent_config": payload["agent_config"],
            "normalizer": payload["normalizer"],
        },
        ckpt,
    )
    export_teacher(ckpt, path)
    policy = GoalJointPolicy.load(path)
    assert policy.observe_phase == phase
    assert policy.command_change_weight == 0.05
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
