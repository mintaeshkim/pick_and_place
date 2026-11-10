"""CPU inference for the current 25-D goal-conditioned joint-action actor."""

from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from agent.goal import GoalNormalizer, GoalSpec
from agent.sac import Actor, SACConfig
from so101.config import ControlConfig, TaskConfig


class GoalJointPolicy:
    def __init__(self, payload):
        if payload.get("format") != "so101_goal_joint_actor" or payload.get("schema_version") != 1:
            raise ValueError("expected an exported SO-101 goal-conditioned joint actor")
        self.metadata = {k: v for k, v in payload.items() if k not in ("actor", "normalizer")}
        self.spec = GoalSpec(**payload["goal_spec"])
        if (self.spec.observation_dim, self.spec.goal_dim, self.spec.action_dim) != (25, 3, 6):
            raise ValueError("policy does not match the current SO-101 observation/action contract")
        self.control = ControlConfig(**payload["control_config"])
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
