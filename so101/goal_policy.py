"""CPU inference for goal-conditioned joint actors, including older state-only exports."""

from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from agent.goal import GoalNormalizer, GoalSpec
from agent.sac import Actor, SACConfig
from so101.config import ControlConfig, TaskConfig
from so101.goal_env import BASE_OBSERVATION_DIM, SO101_GOAL_SPEC


class GoalJointPolicy:
    def __init__(self, payload):
        if payload.get("format") != "so101_goal_joint_actor" or payload.get("schema_version") != 1:
            raise ValueError("expected an exported SO-101 goal-conditioned joint actor")
        self.metadata = {k: v for k, v in payload.items() if k not in ("actor", "normalizer")}
        self.spec = GoalSpec(**payload["goal_spec"])
        if self.spec.observation_dim not in (
            BASE_OBSERVATION_DIM,
            SO101_GOAL_SPEC.observation_dim,
        ) or (self.spec.goal_dim, self.spec.action_dim) != (3, 6):
            raise ValueError("policy does not match the current SO-101 observation/action contract")
        self.command_history_steps = (self.spec.observation_dim - BASE_OBSERVATION_DIM) // 6
        self.command_change_weight = payload.get("reward_config", {}).get(
            "command_change_weight", 0.0
        )
        self.control = ControlConfig(**payload["control_config"])
        if (
            payload.get("action_mode", self.control.joint_action_mode)
            != self.control.joint_action_mode
        ):
            raise ValueError("policy action mode does not match its control config")
        if self.control.joint_delta_reference == "command" and not self.command_history_steps:
            raise ValueError("command-relative policies require issued-command history")
        self.task = TaskConfig(**payload["task_config"])
        names = {field.name for field in fields(SACConfig)}
        config = SACConfig(**{k: v for k, v in payload["agent_config"].items() if k in names})
        self.actor = Actor(self.spec.state_dim, self.spec.action_dim, config).eval()
        self.actor.load_state_dict(payload["actor"])
        self.normalizer = GoalNormalizer(self.spec)
        self.normalizer.load_state_dict(payload["normalizer"])

    @classmethod
    def load(cls, path: str | Path):
        return cls(torch.load(path, map_location="cpu", weights_only=False))

    def action(self, observation):
        raw = np.r_[observation["observation"], observation["desired_goal"]]
        if not np.isfinite(raw).all():
            raise ValueError("policy observations and goals must be finite")
        state = self.normalizer.state(observation)
        with torch.inference_mode():
            return self.actor.deterministic(torch.from_numpy(state).unsqueeze(0))[0].numpy()
