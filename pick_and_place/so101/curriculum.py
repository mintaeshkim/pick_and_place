"""Small success-gated reset curriculum for sparse object manipulation."""

from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

import gymnasium as gym
import numpy as np

from pick_and_place.so101.config import ResetConfig
from pick_and_place.so101.env import RESET_STAGES, ResetStage


@dataclass(frozen=True, slots=True)
class CurriculumPhase:
    name: str
    reset: ResetConfig
    target_stage: ResetStage | None
    success_threshold: float | None
    min_episodes: int = 50
    window: int = 50


def default_curriculum() -> tuple[CurriculumPhase, ...]:
    return (
        CurriculumPhase("carry", ResetConfig((1, 0, 0, 0)), "grasped", 0.60),
        CurriculumPhase(
            "grasp",
            ResetConfig((0.25, 0.75, 0, 0), air_goal_probability=1.0),
            "grasp_ready",
            0.50,
        ),
        CurriculumPhase(
            "pick",
            ResetConfig((0.15, 0.20, 0.65, 0), air_goal_probability=1.0),
            "pregrasp",
            0.50,
        ),
        CurriculumPhase("home", ResetConfig((0.10, 0.15, 0.25, 0.50)), "full", 0.40),
        CurriculumPhase("full", ResetConfig((0, 0, 0, 1)), None, None),
    )


class CurriculumManager:
    def __init__(
        self,
        phases: tuple[CurriculumPhase, ...] | None = None,
        start_phase: str | None = None,
    ):
        self.phases = phases or default_curriculum()
        if not self.phases or len({phase.name for phase in self.phases}) != len(self.phases):
            raise ValueError("curriculum phases must be non-empty and uniquely named")
        for phase in self.phases:
            if phase.target_stage is not None and phase.target_stage not in RESET_STAGES:
                raise ValueError(f"unknown target stage: {phase.target_stage}")
            if phase.success_threshold is not None and not 0 <= phase.success_threshold <= 1:
                raise ValueError("success threshold must be between zero and one")
            if phase.min_episodes < 1 or phase.window < phase.min_episodes:
                raise ValueError("curriculum window must cover its minimum episode count")
        names = [phase.name for phase in self.phases]
        if start_phase is not None and start_phase not in names:
            raise ValueError(f"unknown curriculum start phase: {start_phase}")
        self.phase_index = names.index(start_phase) if start_phase is not None else 0
        self.phase_episodes = 0
        capacity = max(phase.window for phase in self.phases)
        self.history = {stage: deque(maxlen=capacity) for stage in RESET_STAGES}

    @property
    def phase(self) -> CurriculumPhase:
        return self.phases[self.phase_index]

    @property
    def target_history(self) -> list[bool]:
        if self.phase.target_stage is None:
            return []
        return list(self.history[self.phase.target_stage])[-self.phase.window :]

    @property
    def success_rate(self) -> float | None:
        return float(np.mean(self.target_history)) if self.target_history else None

    def apply(self, env: gym.Env) -> None:
        env.unwrapped.set_reset_distribution(self.phase.reset)

    def record(self, stage: ResetStage, success: bool) -> bool:
        self.history[stage].append(bool(success))
        self.phase_episodes += 1
        phase = self.phase
        if (
            phase.target_stage is None
            or len(self.target_history) < phase.min_episodes
            or self.success_rate is None
            or self.success_rate < phase.success_threshold
            or self.phase_index == len(self.phases) - 1
        ):
            return False
        self.phase_index += 1
        self.phase_episodes = 0
        for values in self.history.values():
            values.clear()
        return True

    def state_dict(self) -> dict[str, Any]:
        return {
            "phases": [asdict(phase) for phase in self.phases],
            "phase_index": self.phase_index,
            "phase_episodes": self.phase_episodes,
            "history": {stage: list(values) for stage, values in self.history.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state["phases"] != [asdict(phase) for phase in self.phases]:
            raise ValueError("checkpoint curriculum does not match this run")
        self.phase_index = int(state["phase_index"])
        self.phase_episodes = int(state["phase_episodes"])
        if not 0 <= self.phase_index < len(self.phases):
            raise ValueError("checkpoint curriculum phase is out of range")
        for stage in RESET_STAGES:
            self.history[stage].clear()
            self.history[stage].extend(bool(value) for value in state["history"][stage])
