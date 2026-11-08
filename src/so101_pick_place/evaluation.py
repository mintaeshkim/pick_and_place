"""Deterministic full-task evaluation shared by future policies."""

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class EvaluationTask:
    label: str
    cube_xy_m: tuple[float, float]
    goal_xyz_m: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    task: str
    trial: int
    success: bool
    steps: int
    duration_s: float
    goal_distance_m: float
    safety_interventions: int


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    episodes: list[EpisodeResult]

    @property
    def summary(self) -> dict[str, float | int | None]:
        successes = [episode for episode in self.episodes if episode.success]
        errors = np.array([episode.goal_distance_m for episode in self.episodes])
        total_time = sum(episode.duration_s for episode in self.episodes)
        return {
            "episodes": len(self.episodes),
            "successes": len(successes),
            "success_rate": len(successes) / len(self.episodes),
            "median_goal_distance_m": float(np.median(errors)),
            "p95_goal_distance_m": float(np.percentile(errors, 95)),
            "mean_success_time_s": (
                float(np.mean([episode.duration_s for episode in successes])) if successes else None
            ),
            "successes_per_minute": 60.0 * len(successes) / total_time,
            "safety_interventions": sum(episode.safety_interventions for episode in self.episodes),
        }

    def save(self, path: str | Path) -> None:
        payload = {
            "schema_version": 1,
            "summary": self.summary,
            "episodes": [asdict(episode) for episode in self.episodes],
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n")


def load_evaluation_tasks(path: str | Path) -> list[EvaluationTask]:
    payload = json.loads(Path(path).read_text())
    tasks = [
        EvaluationTask(
            task["label"],
            tuple(task["cube_xy_m"]),
            tuple(task["goal_xyz_m"]),
        )
        for task in payload["tasks"]
    ]
    if not tasks or len({task.label for task in tasks}) != len(tasks):
        raise ValueError("evaluation suite must contain uniquely labelled tasks")
    return tasks


def evaluate_policy(
    env: gym.Env,
    policy: Callable[[dict[str, NDArray]], NDArray],
    tasks: list[EvaluationTask],
    trials: int = 1,
) -> EvaluationReport:
    if trials < 1:
        raise ValueError("trials must be positive")
    if not tasks:
        raise ValueError("at least one evaluation task is required")
    fps = env.unwrapped.task.fps
    episodes = []
    for task in tasks:
        for trial in range(trials):
            reset_policy = getattr(policy, "reset", None)
            if reset_policy is not None:
                reset_policy()
            observation, info = env.reset(
                options={
                    "cube_xy_m": task.cube_xy_m,
                    "goal_xyz_m": task.goal_xyz_m,
                }
            )
            steps = safety_interventions = 0
            success = False
            terminated = truncated = False
            while not (terminated or truncated):
                observation, _, terminated, truncated, info = env.step(policy(observation))
                record_executed = getattr(policy, "record_executed", None)
                if record_executed is not None:
                    record_executed(info)
                steps += 1
                safety_interventions += int(info.get("safety_intervened", False))
                success = bool(info["is_success"])
                if success:
                    break
            episodes.append(
                EpisodeResult(
                    task.label,
                    trial,
                    success,
                    steps,
                    steps / fps,
                    float(info["goal_distance_m"]),
                    safety_interventions,
                )
            )
    return EvaluationReport(episodes)
