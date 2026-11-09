"""Check BC in closed loop before learning values from demonstrations."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from agent.goal import GoalNormalizer
from agent.sac import SACAgent
from so101.goal_env import SO101GoalEnv


def evaluate_bc(
    env: SO101GoalEnv,
    agent: SACAgent,
    normalizer: GoalNormalizer,
    training_seeds: Sequence[int] = (),
    seed: int = 2_000_000,
    episodes: int = 20,
    min_lift_rate: float = 0.8,
) -> dict[str, Any]:
    if episodes < 1 or not 0 < min_lift_rate <= 1:
        raise ValueError("BC validation needs positive episodes and a lift rate in (0, 1]")
    training_seeds = list(dict.fromkeys(training_seeds))
    heldout_seeds = list(range(seed, seed + episodes))
    if set(training_seeds) & set(heldout_seeds):
        raise ValueError("BC validation seeds must not overlap demonstration seeds")
    training_seeds = training_seeds[:episodes]
    required_steps = int(np.ceil(0.2 * env.task.fps))
    results = {}
    for split, seeds in (("training", training_seeds), ("heldout", heldout_seeds)):
        if not seeds:
            continue
        for deterministic in (True, False):
            torch.manual_seed(seed)
            records = []
            for episode_seed in seeds:
                observation, _ = env.reset(seed=episode_seed)
                streak = longest = 0
                terminated = truncated = False
                while not (terminated or truncated):
                    action = agent.act(normalizer.state(observation), deterministic=deterministic)
                    observation, _, terminated, truncated, info = env.step(action)
                    lifted = (
                        info["cube_gripper_contact"] and info["cube_position_true_m"][2] >= 0.06
                    )
                    streak = streak + 1 if lifted else 0
                    longest = max(longest, streak)
                records.append(
                    {
                        "seed": episode_seed,
                        "contact_lift": longest >= required_steps,
                        "longest_contact_lift_steps": longest,
                        "success": bool(info["is_success"]),
                        "final_distance_m": float(info["goal_distance_m"]),
                    }
                )
            mode = "deterministic" if deterministic else "stochastic"
            summary = {
                "lift_rate": float(np.mean([r["contact_lift"] for r in records])),
                "success_rate": float(np.mean([r["success"] for r in records])),
                "episodes": records,
            }
            results[f"{split}_{mode}"] = summary
            print(
                f"BC {split} {mode}: lift={summary['lift_rate']:.0%}, "
                f"goal={summary['success_rate']:.0%}",
                flush=True,
            )
    return {
        "passed": all(
            results[f"heldout_{mode}"]["lift_rate"] >= min_lift_rate
            for mode in ("deterministic", "stochastic")
        ),
        "min_lift_rate": min_lift_rate,
        "lift_height_m": 0.06,
        "required_contact_lift_steps": required_steps,
        "results": results,
    }
