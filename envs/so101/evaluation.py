"""Deterministic SO-101 evaluation with position, lift, and release metrics."""

import numpy as np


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
            velocity = env.world.data.qvel[env.world.cube_dadr : env.world.cube_dadr + 3]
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
