"""Train GC-RLPD on the SO-101 placement task with demonstrations."""

import argparse
import hashlib
import json
import time
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import gymnasium as gym
import torch

from agent.rlpd import DEFAULT_UTD_RATIO, RLPDAgent, RLPDConfig
from agent.training import GoalTrainingConfig, train_goal_agent
from envs.so101_state.config import DEFAULT_NUM_ENVS, TaskConfig
from envs.so101_state.demos import DemoDataset
from envs.so101_state.env import SO101_GOAL_SPEC, SO101_TASK, SO101GoalEnv
from envs.so101_state.randomization import ACTUATOR_DR_RANGES, DYNAMICS_DR_RANGES
from envs.so101_state.simulation import DEFAULT_SCENE


def main() -> None:
    started_at = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--demos", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--dynamics-dr", action="store_true", help="Randomize cube mass and friction"
    )
    parser.add_argument("--actuator-dr", action="store_true", help="Randomize position servo gains")
    parser.add_argument(
        "--task", choices=("frame", "point"), help="Defaults to frame or the saved task on resume"
    )
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument(
        "--num-envs", type=int, help=f"Parallel CPU environments (default: {DEFAULT_NUM_ENVS})"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=(256, 256))
    parser.add_argument("--num-critics", type=int, default=10)
    parser.add_argument(
        "--utd-ratio",
        type=int,
        help=f"Critic updates per transition (default: {DEFAULT_UTD_RATIO})",
    )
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
    args = parser.parse_args()
    previous = (
        json.loads((args.resume.parent / "run_config.json").read_text()) if args.resume else {}
    )
    if args.utd_ratio is None:
        args.utd_ratio = previous.get("agent_config", {}).get("utd_ratio", DEFAULT_UTD_RATIO)
    started_at = previous.get("started_at_unix_s", started_at)

    task = (
        replace(TaskConfig(), success_radius_m=args.success_radius)
        if args.task == "point"
        else SO101_TASK
    )
    dataset = DemoDataset.load(args.demos)
    control = dataset.control_config
    control_metadata = json.loads(json.dumps(asdict(control)))
    if args.resume:
        if (
            bool(previous.get("dynamics_dr")) != args.dynamics_dr
            or bool(previous.get("actuator_dr")) != args.actuator_dr
        ):
            parser.error("resume requires matching physics randomization")
        if previous.get("scene") != DEFAULT_SCENE:
            parser.error("resume requires the shared vision scene")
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
    if args.num_envs is None:
        args.num_envs = DEFAULT_NUM_ENVS
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")
    frame_task = task.goal_type == "frame"
    if frame_task and args.success_radius != task.success_radius_m:
        parser.error("frame placement uses the physical opening to determine success")
    goal_spec = replace(
        SO101_GOAL_SPEC, success_radius=task.success_radius_m, terminal_success=frame_task
    )
    for episode in dataset.episodes:
        episode.validate(goal_spec)
        if episode.metadata["source"] == "sim" and episode.metadata.get("scene") not in (
            None,
            DEFAULT_SCENE,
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
        dynamics_dr=args.dynamics_dr,
        actuator_dr=args.actuator_dr,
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
                    "scene": DEFAULT_SCENE,
                    "dynamics_dr": (
                        {**DYNAMICS_DR_RANGES, "nominal_cube_mass_kg": env.dynamics.nominal_mass}
                        if env.dynamics is not None
                        else None
                    ),
                    "actuator_dr": (
                        {
                            **ACTUATOR_DR_RANGES,
                            "nominal_kp": env.actuation.nominal_kp.tolist(),
                            "nominal_kd": env.actuation.nominal_kd.tolist(),
                        }
                        if env.actuation is not None
                        else None
                    ),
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
                    "started_at_unix_s": started_at,
                    "demonstrations": len(dataset.episodes),
                    "demo_sha256": hashlib.sha256(args.demos.read_bytes()).hexdigest(),
                    **{
                        key: str(value) if isinstance(value, Path) else value
                        for key, value in vars(args).items()
                        if key not in ("dynamics_dr", "actuator_dr")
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
            started_at_unix_s=started_at,
        )
        print(f"Saved {checkpoint}", flush=True)
    finally:
        if training_env is not env:
            training_env.close()
        env.close()
        evaluation_env.close()


if __name__ == "__main__":
    main()
