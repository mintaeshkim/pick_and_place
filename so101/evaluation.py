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


def evaluate_goal_policy(policy, env, episodes, seed, scale):
    results = []
    for index in range(episodes):
        observation, info = env.reset(seed=seed + index)
        cube = info["cube_position_true_m"].copy()
        goal = observation["desired_goal"].copy()
        streak = longest = 0
        tail = []
        for _ in range(policy.spec.horizon):
            action = policy.action(observation)
            action[:5] *= scale
            observation, _, _, _, info = env.step(action)
            contact = bool(info["cube_gripper_contact"])
            lifted = contact and info["cube_position_true_m"][2] >= 0.06
            streak = streak + 1 if lifted else 0
            longest = max(longest, streak)
            velocity = env.base.world.data.qvel[
                env.base.world.cube_dadr : env.base.world.cube_dadr + 3
            ]
            tail.append((float(info["goal_distance_m"]), contact, float(np.linalg.norm(velocity))))
        air = bool(goal[2] > env.task.table_goal_height_m + 0.001)
        lift = longest >= 5
        released_stable = all(d <= 0.01 and not c and v <= 0.01 for d, c, v in tail[-13:])
        results.append(
            {
                "seed": seed + index,
                "cube_xyz_m": cube.tolist(),
                "goal_xyz_m": goal.tolist(),
                "air_goal": air,
                "success": bool(info["is_success"]),
                "success_50mm": tail[-1][0] <= 0.05,
                "success_25mm": tail[-1][0] <= 0.025,
                "lift": lift,
                "final_distance_m": tail[-1][0],
                "lift_and_goal_50mm": lift and tail[-1][0] <= 0.05,
                "lift_and_goal_25mm": lift and tail[-1][0] <= 0.025,
                "lift_and_goal_10mm": lift and tail[-1][0] <= 0.01,
                "released_table_10mm_0p5s": not air and lift and released_stable,
            }
        )
    summary = {
        "episodes": episodes,
        "seed_start": seed,
        "arm_action_scale": scale,
        "success_radius_m": env.goal_spec.success_radius,
        "success_rate": float(np.mean([r["success"] for r in results])),
        "success_50mm": float(np.mean([r["success_50mm"] for r in results])),
        "success_25mm": float(np.mean([r["success_25mm"] for r in results])),
        "lift_rate": float(np.mean([r["lift"] for r in results])),
        "lift_and_goal_50mm": float(np.mean([r["lift_and_goal_50mm"] for r in results])),
        "lift_and_goal_25mm": float(np.mean([r["lift_and_goal_25mm"] for r in results])),
        "lift_and_goal_10mm": float(np.mean([r["lift_and_goal_10mm"] for r in results])),
    }
    for kind, name in ((True, "air"), (False, "table")):
        group = [r for r in results if r["air_goal"] == kind]
        summary[name] = {
            "episodes": len(group),
            **{
                key: float(np.mean([r[key] for r in group])) if group else None
                for key in (
                    "success",
                    "success_50mm",
                    "success_25mm",
                    "lift",
                    "lift_and_goal_50mm",
                    "lift_and_goal_25mm",
                    "lift_and_goal_10mm",
                    "released_table_10mm_0p5s",
                )
            },
        }
    return {"summary": summary, "episodes": results}
