"""Evaluate an exported joint actor in simulation, with optional fitted native gains."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import mujoco
import numpy as np
import torch

from so101.actuator import apply_profile
from so101.goal_env import SO101GoalEnv
from so101.goal_policy import GoalJointPolicy
from so101.kinematics import MujocoPathChecker


def evaluate(policy, env, episodes, seed, scale):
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
                "success_50mm": bool(info["is_success"]),
                "lift": lift,
                "final_distance_m": tail[-1][0],
                "lift_and_goal_50mm": lift and tail[-1][0] <= 0.05,
                "lift_and_goal_10mm": lift and tail[-1][0] <= 0.01,
                "released_table_10mm_0p5s": not air and lift and released_stable,
            }
        )
    summary = {
        "episodes": episodes,
        "seed_start": seed,
        "arm_action_scale": scale,
        "success_50mm": float(np.mean([r["success_50mm"] for r in results])),
        "lift_rate": float(np.mean([r["lift"] for r in results])),
        "lift_and_goal_50mm": float(np.mean([r["lift_and_goal_50mm"] for r in results])),
        "lift_and_goal_10mm": float(np.mean([r["lift_and_goal_10mm"] for r in results])),
    }
    for kind, name in ((True, "air"), (False, "table")):
        group = [r for r in results if r["air_goal"] == kind]
        summary[name] = {
            "episodes": len(group),
            **{
                key: float(np.mean([r[key] for r in group])) if group else None
                for key in (
                    "success_50mm",
                    "lift",
                    "lift_and_goal_50mm",
                    "lift_and_goal_10mm",
                    "released_table_10mm_0p5s",
                )
            },
        }
    return {"summary": summary, "episodes": results}


def record_episode(policy, env, seed, scale, output):
    observation, _ = env.reset(seed=seed)
    world = env.base.world
    checker = MujocoPathChecker(world.model, env.control_config)
    trace, rejected = [], 0
    writer = cv2.VideoWriter(
        str(output / "episode.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), env.task.fps, (640, 480)
    )
    if not writer.isOpened():
        raise OSError("could not open evaluation video")
    try:
        with mujoco.Renderer(world.model, height=480, width=640) as renderer:
            for step in range(policy.spec.horizon):
                before = world.joint_state()
                action = policy.action(observation)
                action[:5] *= scale
                observation, _, _, _, info = env.step(action)
                check = checker.check_path(
                    before[:5], info["joint_target_deg"], float(before[5]), info["gripper_target"]
                )
                rejected += not check.safe
                renderer.update_scene(world.data, camera="scene_camera")
                writer.write(cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))
                trace.append(
                    {
                        "step": step,
                        "action": action.tolist(),
                        "q_measured_deg": before[:5].tolist(),
                        "q_target_deg": info["joint_target_deg"].tolist(),
                        "gripper_target": info["gripper_target"],
                        "cube_xyz_m": observation["achieved_goal"].tolist(),
                        "goal_xyz_m": observation["desired_goal"].tolist(),
                        "shadow_fk_safe": check.safe,
                        "shadow_fk_reason": check.reason,
                    }
                )
    finally:
        writer.release()
    (output / "episode.json").write_text(
        json.dumps({"seed": seed, "shadow_fk_rejected_steps": rejected, "steps": trace}, indent=2)
        + "\n"
    )
    return rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1_000_000)
    parser.add_argument("--actuator-profile", type=Path)
    parser.add_argument("--arm-action-scale", type=float, default=1.0)
    parser.add_argument("--record-seed", type=int)
    args = parser.parse_args()
    if args.episodes < 1 or not 0 < args.arm_action_scale <= 1:
        parser.error("episodes must be positive and action scale must be in (0, 1]")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output must be new or empty")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    policy = GoalJointPolicy.load(args.policy)
    env = SO101GoalEnv(task=policy.task, control=policy.control)
    try:
        if args.actuator_profile:
            apply_profile(env.base.world.model, args.actuator_profile)
        result = evaluate(policy, env, args.episodes, args.seed, args.arm_action_scale)
        result.update(
            policy=str(args.policy.resolve()),
            training_step=policy.metadata["training_step"],
            actuator_profile=str(args.actuator_profile) if args.actuator_profile else None,
            goal_spec=asdict(policy.spec),
        )
        if args.record_seed is not None:
            result["shadow_fk_rejected_steps"] = record_episode(
                policy, env, args.record_seed, args.arm_action_scale, args.output
            )
        (args.output / "evaluation.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        print(json.dumps(result["summary"], indent=2), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
