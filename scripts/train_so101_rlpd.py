"""Train GC-RLPD on the SO-101 placement task with demonstrations."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import gymnasium as gym
import torch

from agent.rlpd import RLPDAgent, RLPDConfig
from agent.training import GoalTrainingConfig, train_goal_agent
from envs.so101_state.config import TaskConfig
from envs.so101_state.demos import DemoDataset
from envs.so101_state.env import (
    SO101_CONTROL,
    SO101_GOAL_SPEC,
    SO101_TASK,
    SO101GoalEnv,
)
from envs.so101_state.simulation import DEFAULT_SCENE, LEGACY_STATE_SCENE, SCENE_ASSETS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--demos", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--scene", choices=SCENE_ASSETS, help="Defaults to vision or the saved scene on resume"
    )
    parser.add_argument(
        "--task", choices=("frame", "point"), help="Defaults to frame or the saved task on resume"
    )
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--num-envs", type=int, help="Parallel CPU environments (default: 1)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--source", choices=("oracle",), default="oracle", help=argparse.SUPPRESS)
    parser.add_argument(
        "--eval-source", choices=("oracle",), default="oracle", help=argparse.SUPPRESS
    )
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=(256, 256))
    parser.add_argument("--num-critics", type=int, default=10)
    parser.add_argument("--utd-ratio", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--random-steps", type=int, default=5_000)
    parser.add_argument("--replay-capacity", type=int, default=1_000_000)
    parser.add_argument("--checkpoint-interval", type=int, default=5_000)
    parser.add_argument("--evaluation-interval", type=int, default=5_000)
    parser.add_argument("--evaluation-episodes", type=int, default=100)
    parser.add_argument(
        "--success-radius", type=float, default=0.025, help="Tolerance for legacy point goals"
    )
    parser.add_argument("--command-change-weight", type=float, default=0.05)
    # Accept launch commands recorded before bounded joint actions became the default.
    parser.add_argument(
        "--command-relative", action="store_true", default=argparse.SUPPRESS, help=argparse.SUPPRESS
    )
    args = parser.parse_args()

    task = (
        replace(TaskConfig(), success_radius_m=args.success_radius)
        if args.task == "point"
        else SO101_TASK
    )
    control = SO101_CONTROL
    control_metadata = json.loads(json.dumps(asdict(control)))
    if args.resume:
        previous = json.loads((args.resume.parent / "run_config.json").read_text())
        saved_scene = previous.get("scene", LEGACY_STATE_SCENE)
        if saved_scene not in SCENE_ASSETS:
            parser.error(f"unknown checkpoint scene {saved_scene!r}")
        if args.scene is not None and args.scene != saved_scene:
            parser.error("--scene must match the checkpoint when resuming")
        args.scene = saved_scene
        task = TaskConfig(**previous["task_config"])
        saved_num_envs = previous.get("num_envs", 1)
        if args.num_envs is not None and args.num_envs != saved_num_envs:
            parser.error("--num-envs must match the checkpoint when resuming")
        args.num_envs = saved_num_envs
        if args.task is not None and args.task != task.goal_type:
            parser.error("--task must match the checkpoint's task when resuming")
        if (
            previous.get("action_mode") != control.joint_action_mode
            or previous.get("control_config") != control_metadata
        ):
            parser.error("changed joint-command rule requires a fresh run, without --resume")
        if (
            previous["goal_spec"]["success_radius"] != args.success_radius
            or previous.get("reward_config", {}).get("command_change_weight", 0.0)
            != args.command_change_weight
        ):
            parser.error("changed reward or success radius requires a fresh run, without --resume")
    args.scene = args.scene or DEFAULT_SCENE
    if args.num_envs is None:
        args.num_envs = 1
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")
    frame_task = task.goal_type == "frame"
    if frame_task and args.success_radius != task.success_radius_m:
        parser.error("frame placement uses the physical opening to determine success")
    goal_spec = replace(
        SO101_GOAL_SPEC, success_radius=task.success_radius_m, terminal_success=frame_task
    )
    dataset = DemoDataset.load(args.demos)
    for episode in dataset.episodes:
        episode.validate(goal_spec)
        if episode.metadata["source"] == "sim" and episode.metadata.get("scene") not in (
            None,
            args.scene,
        ):
            parser.error("simulation demonstrations must match the training scene")
        if episode.metadata.get("goal_type", "point") != task.goal_type:
            parser.error("demonstrations must match the training task")
        if frame_task and not episode.terminated[-1]:
            parser.error("frame demonstrations must end with a successful release")
        if (
            episode.metadata.get("action_mode") != control.joint_action_mode
            or episode.metadata.get("control_config") != control_metadata
        ):
            parser.error("demonstrations must use the training run's joint-command rule")
    if (args.run_dir / "run_config.json").exists() and args.resume is None:
        raise FileExistsError(f"run already exists; pass --resume: {args.run_dir}")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    agent_config = RLPDConfig(
        hidden_dims=tuple(args.hidden_dims), num_critics=args.num_critics, utd_ratio=args.utd_ratio
    )
    training_config = GoalTrainingConfig(
        total_steps=args.steps,
        replay_capacity=args.replay_capacity,
        future_k=0 if frame_task else 4,
        batch_size=args.batch_size,
        random_steps=args.random_steps,
        update_after=args.random_steps,
        checkpoint_interval=args.checkpoint_interval,
        evaluation_interval=args.evaluation_interval,
        evaluation_episodes=args.evaluation_episodes,
        seed=args.seed,
    )
    make_env = partial(
        SO101GoalEnv,
        task=task,
        control=control,
        command_change_weight=args.command_change_weight,
        assets_dir=SCENE_ASSETS[args.scene],
    )
    env = training_env = make_env()
    evaluation_env = make_env()
    try:
        world = env.world
        (args.run_dir / "run_config.json").write_text(
            json.dumps(
                {
                    "algorithm": "GC-RLPD" if frame_task else "GC-RLPD+HER",
                    "environment": "SO101GoalEnv",
                    "action_mode": control.joint_action_mode,
                    "command_history_steps": len(env.encoder.command_history),
                    "reward_config": {
                        "command_change_weight": args.command_change_weight,
                        "command_change_scale": env.command_change_scale.tolist(),
                        "definition": "goal_reward - weight * sum((issued_target_change / scale)**2)",
                    },
                    "actuator": "mujoco_position",
                    "actuator_parameters": {
                        "kp": world.model.actuator_gainprm[world.actuators, 0].tolist(),
                        "kv": (-world.model.actuator_biasprm[world.actuators, 2]).tolist(),
                        "force_range_nm": world.model.actuator_forcerange[world.actuators].tolist(),
                    },
                    "control_config": control_metadata,
                    "task_config": asdict(task),
                    "goal_spec": asdict(goal_spec),
                    "agent_config": asdict(agent_config),
                    "training_config": asdict(training_config),
                    "demonstrations": len(dataset.episodes),
                    "demo_sha256": hashlib.sha256(args.demos.read_bytes()).hexdigest(),
                    **{
                        key: str(value) if isinstance(value, Path) else value
                        for key, value in vars(args).items()
                    },
                },
                indent=2,
            )
            + "\n"
        )
        torch.set_num_threads(1)
        torch.manual_seed(args.seed)
        agent = RLPDAgent(goal_spec.state_dim, goal_spec.action_dim, agent_config, args.device)
        if args.num_envs > 1:
            training_env = gym.vector.AsyncVectorEnv(
                [make_env] * args.num_envs, context="spawn", autoreset_mode="Disabled"
            )
        checkpoint = train_goal_agent(
            training_env,
            evaluation_env,
            agent,
            goal_spec,
            args.run_dir,
            training_config,
            args.resume,
            tuple(
                replace(
                    episode.goal_episode(),
                    reward_offsets=-env.command_change_cost(episode.observations[1:]),
                )
                for episode in dataset.episodes
            ),
        )
        print(f"Saved {checkpoint}", flush=True)
    finally:
        if training_env is not env:
            training_env.close()
        env.close()
        evaluation_env.close()


if __name__ == "__main__":
    main()
