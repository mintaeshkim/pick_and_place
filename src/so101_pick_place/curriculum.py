"""Success-gated curriculum for sparse-reward online training."""

from collections import deque
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

import gymnasium as gym
import numpy as np

from so101_pick_place.config import CurriculumConfig
from so101_pick_place.env import CURRICULUM_STAGES, CurriculumStage


@dataclass(frozen=True, slots=True)
class CurriculumPhase:
    name: str
    reset: CurriculumConfig
    target_stage: CurriculumStage | None
    success_threshold: float | None
    min_episodes: int = 100
    window: int = 100

    def __post_init__(self) -> None:
        if self.target_stage is not None and self.target_stage not in CURRICULUM_STAGES:
            raise ValueError(f"unknown target stage: {self.target_stage}")
        if self.success_threshold is not None and not 0 <= self.success_threshold <= 1:
            raise ValueError("success threshold must be between zero and one")
        if self.min_episodes < 1 or self.window < self.min_episodes:
            raise ValueError("curriculum window must cover the positive minimum episode count")


@dataclass(frozen=True, slots=True)
class CurriculumTransition:
    previous: str
    current: str
    target_stage: CurriculumStage
    episodes: int
    success_rate: float


def default_curriculum(min_episodes: int = 100, window: int = 100) -> tuple[CurriculumPhase, ...]:
    """Progress from releasing an already-held cube to the real task distribution."""

    def phase(
        name: str,
        weights: tuple[float, float, float],
        target: CurriculumStage | None,
        threshold: float | None,
        *,
        place_height: tuple[float, float] = (0.055, 0.09),
        place_distance: tuple[float, float] = (0.015, 0.06),
        grasp_distance: tuple[float, float] | None = None,
        full_blend: float = 1.0,
        full_random: bool = False,
    ) -> CurriculumPhase:
        return CurriculumPhase(
            name,
            CurriculumConfig(
                stage_weights=weights,
                place_height_m=place_height,
                place_goal_distance_m=place_distance,
                grasp_goal_distance_m=grasp_distance,
                full_start_blend=full_blend,
                full_random_task=full_random,
            ),
            target,
            threshold,
            min_episodes,
            window,
        )

    return (
        phase(
            "release",
            (1, 0, 0),
            "place",
            0.90,
            place_height=(0.047, 0.052),
            place_distance=(0.0, 0.0),
        ),
        phase("carry", (1, 0, 0), "place", 0.85),
        phase("grasp_release", (0.2, 0.8, 0), "grasp", 0.80, grasp_distance=(0.0, 0.006)),
        phase("grasp_carry", (0.2, 0.8, 0), "grasp", 0.75, grasp_distance=(0.015, 0.06)),
        phase("grasp_task", (0.2, 0.8, 0), "grasp", 0.70),
        phase("approach", (0.15, 0.25, 0.60), "full", 0.70, full_blend=0.5),
        phase("home", (0.1, 0.2, 0.7), "full", 0.70),
        phase("full", (0, 0, 1), None, None, full_random=True),
    )


class CurriculumManager:
    def __init__(self, phases: Iterable[CurriculumPhase] | None = None):
        self.phases = tuple(phases or default_curriculum())
        if not self.phases:
            raise ValueError("curriculum requires at least one phase")
        if len({phase.name for phase in self.phases}) != len(self.phases):
            raise ValueError("curriculum phase names must be unique")
        self.phase_index = 0
        self.phase_episodes = 0
        capacity = max(phase.window for phase in self.phases)
        self.history = {stage: deque(maxlen=capacity) for stage in CURRICULUM_STAGES}

    @property
    def phase(self) -> CurriculumPhase:
        return self.phases[self.phase_index]

    @property
    def target_history(self) -> list[bool]:
        stage = self.phase.target_stage
        if stage is None:
            return []
        return list(self.history[stage])[-self.phase.window :]

    @property
    def success_rate(self) -> float | None:
        values = self.target_history
        return float(np.mean(values)) if values else None

    def apply(self, env: gym.Env) -> None:
        setter = getattr(env.unwrapped, "set_curriculum", None)
        if setter is None:
            raise TypeError("training environment does not support curriculum updates")
        setter(self.phase.reset)

    def record(self, stage: str, success: bool) -> CurriculumTransition | None:
        if stage not in CURRICULUM_STAGES:
            raise ValueError(f"unknown curriculum stage: {stage}")
        self.history[stage].append(bool(success))
        self.phase_episodes += 1
        phase = self.phase
        values = self.target_history
        rate = self.success_rate
        if (
            phase.target_stage is None
            or phase.success_threshold is None
            or len(values) < phase.min_episodes
            or rate is None
            or rate < phase.success_threshold
            or self.phase_index == len(self.phases) - 1
        ):
            return None

        transition = CurriculumTransition(
            phase.name,
            self.phases[self.phase_index + 1].name,
            phase.target_stage,
            len(values),
            rate,
        )
        self.phase_index += 1
        self.phase_episodes = 0
        for history in self.history.values():
            history.clear()
        return transition

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "phases": [asdict(phase) for phase in self.phases],
            "phase_index": self.phase_index,
            "phase_episodes": self.phase_episodes,
            "history": {stage: list(values) for stage, values in self.history.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("schema_version") != 1:
            raise ValueError("unsupported curriculum checkpoint schema")
        if state["phases"] != [asdict(phase) for phase in self.phases]:
            raise ValueError("checkpoint curriculum schedule does not match this run")
        index = int(state["phase_index"])
        if not 0 <= index < len(self.phases):
            raise ValueError("checkpoint curriculum phase is out of range")
        self.phase_index = index
        self.phase_episodes = int(state["phase_episodes"])
        for stage in CURRICULUM_STAGES:
            self.history[stage].clear()
            self.history[stage].extend(bool(value) for value in state["history"][stage])
