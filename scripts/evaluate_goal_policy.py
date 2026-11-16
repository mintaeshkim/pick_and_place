"""Evaluate an exported joint actor in simulation."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import mujoco
import torch

from envs.so101_state.env import SO101GoalEnv
from envs.so101_state.evaluation import evaluate_goal_policy as evaluate
from envs.so101_state.goal_policy import GoalJointPolicy
from envs.so101_state.kinematics import MujocoPathChecker
from envs.so101_state.simulation import LEGACY_STATE_SCENE, SCENE_ASSETS


def record_episode(policy, env, seed, scale, output):
    observation, _ = env.reset(seed=seed)
    world = env.world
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
                observation, _, terminated, truncated, info = env.step(action)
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
                        "is_success": bool(info["is_success"]),
                        "shadow_fk_safe": check.safe,
                        "shadow_fk_reason": check.reason,
                    }
                )
                if terminated or truncated:
                    break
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
    parser.add_argument(
        "--scene", choices=SCENE_ASSETS, help="Override the policy's training scene"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1_000_000)
    parser.add_argument("--arm-action-scale", type=float, default=1.0)
    parser.add_argument("--record-seed", type=int)
    args = parser.parse_args()
    if args.episodes < 1 or not 0 < args.arm_action_scale <= 1:
        parser.error("episodes must be positive and action scale must be in (0, 1]")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output must be new or empty")
    torch.set_num_threads(1)
    policy = GoalJointPolicy.load(args.policy)
    scene = args.scene or policy.metadata.get("scene", LEGACY_STATE_SCENE)
    if scene not in SCENE_ASSETS:
        parser.error(f"unknown policy scene {scene!r}")
    args.output.mkdir(parents=True, exist_ok=True)
    env = SO101GoalEnv(
        task=policy.task,
        control=policy.control,
        command_change_weight=policy.command_change_weight,
        assets_dir=SCENE_ASSETS[scene],
    )
    try:
        result = evaluate(policy, env, args.episodes, args.seed, args.arm_action_scale)
        result.update(
            policy=str(args.policy.resolve()),
            training_step=policy.metadata["training_step"],
            scene=scene,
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
