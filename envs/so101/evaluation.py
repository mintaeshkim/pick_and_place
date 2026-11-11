"""Deterministic SO-101 evaluation with position, lift, and release metrics."""

import numpy as np


def evaluate_goal_policy(policy, env, episodes, seed, scale):
    results = []
    frame_task = env.goal_spec.terminal_success
    for index in range(episodes):
        observation, info = env.reset(seed=seed + index)
        cube = info["cube_position_true_m"].copy()
        goal = observation["desired_goal"].copy()
        streak = longest = 0
        tail = []
        for step in range(policy.spec.horizon):
            action = policy.action(observation)
            action[:5] *= scale
            observation, _, terminated, truncated, info = env.step(action)
            if not frame_task:
                contact = bool(info["cube_gripper_contact"])
                lifted = contact and info["cube_position_true_m"][2] >= 0.06
                streak = streak + 1 if lifted else 0
                longest = max(longest, streak)
                tail.append((float(info["goal_distance_m"]), contact, env.world.cube_speed))
            if terminated or truncated:
                break
        result = {
            "seed": seed + index,
            "cube_xyz_m": cube.tolist(),
            "goal_xyz_m": goal.tolist(),
            "success": bool(info["is_success"]),
            "final_distance_m": float(info["goal_distance_m"]),
            "steps": step + 1,
            "elapsed_s": float(info["elapsed_s"]),
        }
        if frame_task:
            results.append({**result, "picked": bool(info["picked"])})
            continue
        air = bool(goal[2] > env.task.table_goal_height_m + 0.001)
        lift = longest >= 5
        released_stable = len(tail) >= 13 and all(
            d <= 0.01 and not c and v <= 0.01 for d, c, v in tail[-13:]
        )
        results.append(
            {
                **result,
                "air_goal": air,
                "success_50mm": tail[-1][0] <= 0.05,
                "success_25mm": tail[-1][0] <= 0.025,
                "lift": lift,
                "lift_and_goal_50mm": lift and tail[-1][0] <= 0.05,
                "lift_and_goal_25mm": lift and tail[-1][0] <= 0.025,
                "lift_and_goal_10mm": lift and tail[-1][0] <= 0.01,
                "released_table_10mm_0p5s": not air and lift and released_stable,
            }
        )
    if frame_task:
        durations = [r["elapsed_s"] for r in results if r["success"]]
        return {
            "summary": {
                "episodes": episodes,
                "seed_start": seed,
                "arm_action_scale": scale,
                "goal_type": "frame",
                "success_rate": len(durations) / episodes,
                "lift_rate": float(np.mean([r["picked"] for r in results])),
                "mean_success_duration_s": float(np.mean(durations)) if durations else None,
            },
            "episodes": results,
        }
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
