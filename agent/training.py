"""Shared online SAC training for fixed-horizon goal environments."""

import csv
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch

from agent.goal import GoalNormalizer, GoalSpec
from agent.replay import FutureGoalReplayBuffer, GoalEpisode
from agent.rlpd import RLPDAgent
from agent.sac import SACAgent


@dataclass(frozen=True, slots=True)
class GoalTrainingConfig:
    total_steps: int = 1_000_000
    replay_capacity: int = 1_000_000
    future_k: int = 4
    batch_size: int = 256
    random_steps: int = 10_000
    update_after: int = 1_000
    updates_per_step: int = 1
    checkpoint_interval: int = 100_000
    evaluation_interval: int = 50_000
    evaluation_episodes: int = 100
    bc_updates: int = 0
    demo_her_updates: int = 0
    demo_fraction_start: float = 0.0
    demo_fraction_end: float = 0.0
    demo_fraction_decay_steps: int = 250_000
    seed: int = 0


class _CSVLogger:
    def __init__(self, path: Path, fields: list[str]):
        self.path, self.fields = path, fields

    def write(self, row: dict[str, Any]) -> None:
        new_file = not self.path.exists()
        with self.path.open("a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=self.fields)
            if new_file:
                writer.writeheader()
            writer.writerow({field: row.get(field, "") for field in self.fields})


def sample_goal_batch(
    replay: FutureGoalReplayBuffer,
    demo_replay: FutureGoalReplayBuffer | None,
    batch_size: int,
    demo_fraction: float,
    utd_ratio: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Keep the source ratio in every UTD minibatch; HER runs inside each replay."""
    demo_count = round(batch_size * demo_fraction) if demo_replay is not None else 0
    sources = ((replay, batch_size - demo_count), (demo_replay, demo_count))
    parts = [
        source.sample(count * utd_ratio, device)
        for source, count in sources
        if source is not None and count
    ]
    return {
        key: torch.cat(
            [part[key].reshape(utd_ratio, -1, *part[key].shape[1:]) for part in parts], dim=1
        ).flatten(0, 1)
        for key in parts[0]
    }


def _lift_streak(info: dict[str, Any], streak: int) -> int:
    """Optional SO-101 telemetry: contact and cube center above 60 mm."""
    cube = info.get("cube_position_true_m")
    lifted = cube is not None and info.get("cube_gripper_contact", False) and cube[2] >= 0.06
    return streak + 1 if lifted else 0


def evaluate_goal_env(
    env: gym.Env,
    agent: SACAgent,
    normalizer: GoalNormalizer,
    episodes: int,
    seed: int,
) -> dict[str, float]:
    successes, distances, returns, lifts, reward_offsets = [], [], [], [], []
    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + episode)
        episode_return = 0.0
        offset_sum = 0.0
        streak = longest = 0
        terminated = truncated = False
        while not (terminated or truncated):
            action = agent.act(normalizer.state(observation), deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            episode_return += float(reward)
            offset_sum += float(info.get("reward_offset", 0.0))
            streak = _lift_streak(info, streak)
            longest = max(longest, streak)
        successes.append(float(info["is_success"]))
        distances.append(
            float(np.linalg.norm(observation["achieved_goal"] - observation["desired_goal"]))
        )
        returns.append(episode_return)
        reward_offsets.append(offset_sum)
        if "cube_gripper_contact" in info:
            lifts.append(float(longest >= 5))
    result = {
        "episodes": float(episodes),
        "success_rate": float(np.mean(successes)),
        "mean_final_distance_m": float(np.mean(distances)),
        "mean_return": float(np.mean(returns)),
        "mean_reward_offset_sum": float(np.mean(reward_offsets)),
    }
    if lifts:
        result["lift_success_rate"] = float(np.mean(lifts))
    return result


def _save_checkpoint(
    path: Path,
    agent: SACAgent,
    replay: FutureGoalReplayBuffer,
    normalizer: GoalNormalizer,
    config: GoalTrainingConfig,
    step: int,
    episode: int,
    rng: np.random.Generator,
    stage: str = "online",
    demo_replay: FutureGoalReplayBuffer | None = None,
) -> None:
    payload = {
        "schema_version": 1,
        "stage": stage,
        "agent_type": type(agent).__name__,
        "step": step,
        "episode": episode,
        "config": asdict(config),
        "sac_config": asdict(agent.config),
        "agent_config": asdict(agent.config),
        "agent": agent.state_dict(),
        "replay": replay.state_dict(),
        "normalizer": normalizer.state_dict(),
        "rng": rng.bit_generator.state,
        "demo_rng": demo_replay.rng.bit_generator.state if demo_replay is not None else None,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _load_checkpoint(
    path: str | Path,
    agent: SACAgent,
    replay: FutureGoalReplayBuffer,
    normalizer: GoalNormalizer,
    rng: np.random.Generator,
    demo_replay: FutureGoalReplayBuffer | None = None,
) -> tuple[int, int]:
    payload = torch.load(path, map_location=agent.device, weights_only=False)
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported goal-training checkpoint schema")
    if payload.get("stage", "online") != "online":
        raise ValueError("--resume requires an online checkpoint; BC validation cannot be skipped")
    if payload.get("agent_type", "SACAgent") != type(agent).__name__:
        raise ValueError("checkpoint agent type does not match the requested algorithm")
    agent.load_state_dict(payload["agent"])
    replay.load_state_dict(payload["replay"])
    normalizer.load_state_dict(payload["normalizer"])
    rng.bit_generator.state = payload["rng"]
    if demo_replay is not None and payload.get("demo_rng") is not None:
        demo_replay.rng.bit_generator.state = payload["demo_rng"]
    torch.set_rng_state(payload["torch_rng"].cpu())
    if torch.cuda.is_available() and payload.get("cuda_rng") is not None:
        torch.cuda.set_rng_state_all([state.cpu() for state in payload["cuda_rng"]])
    return int(payload["step"]), int(payload["episode"])


def train_goal_agent(
    env: gym.Env,
    evaluation_env: gym.Env,
    agent: SACAgent,
    spec: GoalSpec,
    run_dir: str | Path,
    config: GoalTrainingConfig | None = None,
    resume: str | Path | None = None,
    demonstrations: Sequence[GoalEpisode] = (),
    validate_bc: Callable[[SACAgent, GoalNormalizer], dict[str, Any]] | None = None,
) -> Path:
    config = config or GoalTrainingConfig()
    is_rlpd = isinstance(agent, RLPDAgent)
    counts = (
        config.total_steps,
        config.replay_capacity,
        config.batch_size,
        config.updates_per_step,
        config.evaluation_episodes,
        config.checkpoint_interval,
        config.evaluation_interval,
    )
    nonnegative = (
        config.random_steps,
        config.update_after,
        config.future_k,
        config.bc_updates,
        config.demo_her_updates,
        config.demo_fraction_decay_steps,
    )
    if min(counts) < 1 or min(nonnegative) < 0:
        raise ValueError("goal-training counts are invalid")
    fractions = (config.demo_fraction_start, config.demo_fraction_end)
    if not all(0.0 <= fraction <= 1.0 for fraction in fractions):
        raise ValueError("demo fractions must be between zero and one")
    if is_rlpd and (
        config.bc_updates
        or config.demo_her_updates
        or fractions != (0.5, 0.5)
        or config.updates_per_step != 1
        or config.batch_size % 2
    ):
        raise ValueError(
            "RLPD requires no pretraining, fixed 50:50 data, and one actor update per step"
        )
    uses_demos = config.bc_updates or config.demo_her_updates or max(fractions) > 0
    if uses_demos and not demonstrations:
        raise ValueError("demo warm start requires demonstrations")
    if config.bc_updates and validate_bc is None:
        raise ValueError("BC warm start requires a closed-loop rollout validator")
    if resume is None and config.demo_her_updates and not config.bc_updates:
        raise ValueError("demo-HER warm start requires BC and grasp/lift validation first")
    if config.total_steps % spec.horizon:
        raise ValueError(f"total_steps must be divisible by the {spec.horizon}-step horizon")
    if agent.state_dim != spec.state_dim or agent.action_dim != spec.action_dim:
        raise ValueError("agent dimensions do not match the goal environment")

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    replay = FutureGoalReplayBuffer(
        spec.observation_dim,
        spec.goal_dim,
        spec.action_dim,
        spec.horizon,
        config.replay_capacity,
        config.future_k,
        spec.success_radius,
        config.seed,
    )
    demo_replay = None
    if demonstrations:
        demo_replay = FutureGoalReplayBuffer(
            spec.observation_dim,
            spec.goal_dim,
            spec.action_dim,
            spec.horizon,
            len(demonstrations) * spec.horizon,
            config.future_k,
            spec.success_radius,
            config.seed + 1,
        )
        for demonstration in demonstrations:
            demo_replay.add_episode(demonstration)
    normalizer = GoalNormalizer(spec)
    rng = np.random.default_rng(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    step = episode_index = 0
    if resume is not None:
        step, episode_index = _load_checkpoint(resume, agent, replay, normalizer, rng, demo_replay)
    elif demo_replay is not None:
        for demonstration in demonstrations:
            normalizer.update(
                demonstration.observations,
                demonstration.achieved_goals,
                demonstration.desired_goal,
            )

        pretraining: dict[str, Any] = {"demonstrations": len(demonstrations)}
        log = _CSVLogger(
            run_dir / "pretraining.csv",
            [
                "stage",
                "update",
                "loss",
                "mean_log_probability",
                "action_mse",
                "sampled_action_mse",
                "max_abs_latent_mean",
                "mean_log_std",
            ],
        )
        for stage, updates in (("bc", config.bc_updates), ("demo_her", config.demo_her_updates)):
            if not updates:
                continue
            pretraining["stage"] = stage
            losses = []
            for update in range(1, updates + 1):
                batch = normalizer.normalize_batch(
                    demo_replay.sample(config.batch_size, agent.device, relabel=stage != "bc")
                )
                loss = (
                    agent.behavior_clone(batch) if stage == "bc" else agent.pretrain_critic(batch)
                )
                losses.append(loss)
                if update == 1 or update % 250 == 0 or update == updates:
                    devices = [agent.device.index or 0] if agent.device.type == "cuda" else []
                    with torch.random.fork_rng(devices=devices), torch.no_grad():
                        mean, log_std = agent.actor(batch["state"])
                        action, logp = agent.actor.sample(batch["state"])
                        metrics = {
                            "mean_log_probability": float(logp.mean()),
                            "action_mse": float((mean.tanh() - batch["action"]).square().mean()),
                            "sampled_action_mse": float((action - batch["action"]).square().mean()),
                            "max_abs_latent_mean": float(mean.abs().max()),
                            "mean_log_std": float(log_std.mean()),
                        }
                    log.write({"stage": stage, "update": update, "loss": loss, **metrics})
            prefix = "bc" if stage == "bc" else "critic"
            pretraining.update(
                {
                    f"{stage}_updates": updates,
                    f"{prefix}_loss_first": losses[0],
                    f"{prefix}_loss_last": losses[-1],
                    f"{stage}_policy": metrics,
                }
            )
            _save_checkpoint(
                run_dir / f"{stage}_checkpoint.pt",
                agent,
                replay,
                normalizer,
                config,
                step,
                episode_index,
                rng,
                stage=stage,
                demo_replay=demo_replay,
            )
            if stage == "bc":
                assert validate_bc is not None
                devices = [agent.device.index or 0] if agent.device.type == "cuda" else []
                with torch.random.fork_rng(devices=devices):
                    validation = validate_bc(agent, normalizer)
                pretraining["bc_validation"] = validation
                (run_dir / "bc_evaluation.json").write_text(json.dumps(validation, indent=2) + "\n")
                if not validation["passed"]:
                    pretraining["stage"] = "bc_validation_failed"
            (run_dir / "pretraining.json").write_text(json.dumps(pretraining, indent=2) + "\n")
            if pretraining["stage"] == "bc_validation_failed":
                raise RuntimeError(
                    "BC grasp/lift validation failed; critic and online training were not started. "
                    f"Inspect {run_dir / 'bc_evaluation.json'} and bc_checkpoint.pt."
                )

    progress = _CSVLogger(
        run_dir / "progress.csv",
        [
            "step",
            "episode",
            "replay_size",
            "return",
            "reward_offset_sum",
            "success",
            "final_distance_m",
            "steps_per_second",
            "critic_loss",
            "actor_loss",
            "alpha",
            "mean_q",
            "mean_data_q",
            "mean_target_q",
            "mean_log_probability",
            "demo_fraction",
            "critic_updates",
            "actor_updates",
            "lifted_with_contact",
            "max_cube_height_m",
        ],
    )
    evaluations = _CSVLogger(
        run_dir / "evaluation.csv",
        [
            "step",
            "episodes",
            "success_rate",
            "lift_success_rate",
            "mean_final_distance_m",
            "mean_return",
            "mean_reward_offset_sum",
        ],
    )
    next_checkpoint = (step // config.checkpoint_interval + 1) * config.checkpoint_interval
    next_evaluation = (step // config.evaluation_interval + 1) * config.evaluation_interval
    checkpoint = run_dir / "checkpoint.pt"
    best_checkpoint = run_dir / "best_checkpoint.pt"
    best_evaluation_path = run_dir / "best_evaluation.json"
    best_success_rate = -1.0
    if best_evaluation_path.exists():
        best_success_rate = float(json.loads(best_evaluation_path.read_text())["success_rate"])
    (run_dir / "training_config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    if is_rlpd and resume is None:
        _save_checkpoint(
            checkpoint,
            agent,
            replay,
            normalizer,
            config,
            step,
            episode_index,
            rng,
            demo_replay=demo_replay,
        )

    def update_agent() -> dict[str, float]:
        batch = sample_goal_batch(
            replay,
            demo_replay,
            config.batch_size,
            demo_fraction,
            agent.config.utd_ratio if is_rlpd else 1,
            agent.device,
        )
        return agent.update(normalizer.normalize_batch(batch))

    while step < config.total_steps:
        observation, _ = env.reset(seed=config.seed + episode_index)
        observations = [np.asarray(observation["observation"])]
        achieved_goals = [np.asarray(observation["achieved_goal"])]
        desired_goal = np.asarray(observation["desired_goal"], dtype=np.float32)
        actions, terminated_flags, reward_offsets = [], [], []
        episode_return = 0.0
        started = time.perf_counter()
        info: dict[str, Any] = {}
        metrics = []
        streak = longest_lift = 0
        decay = min(step / max(config.demo_fraction_decay_steps, 1), 1.0)
        demo_fraction = config.demo_fraction_start + decay * (
            config.demo_fraction_end - config.demo_fraction_start
        )

        for _ in range(spec.horizon):
            state = normalizer.state(observation)
            action = (
                rng.uniform(-1.0, 1.0, spec.action_dim).astype(np.float32)
                if step < config.random_steps
                else agent.act(state)
            )
            observation, reward, terminated, truncated, info = env.step(action)
            observations.append(np.asarray(observation["observation"]))
            achieved_goals.append(np.asarray(observation["achieved_goal"]))
            actions.append(action)
            terminated_flags.append(terminated)
            reward_offsets.append(float(info.get("reward_offset", 0.0)))
            episode_return += float(reward)
            step += 1
            streak = _lift_streak(info, streak)
            longest_lift = max(longest_lift, streak)
            if is_rlpd and replay.size >= max(config.update_after, config.batch_size):
                metrics.append(update_agent())
            if terminated or truncated:
                break

        if len(actions) != spec.horizon:
            raise RuntimeError(f"episode ended before its {spec.horizon}-step time limit")
        replay.add_episode(
            GoalEpisode(
                np.asarray(observations, dtype=np.float32),
                np.asarray(achieved_goals, dtype=np.float32),
                desired_goal,
                np.asarray(actions, dtype=np.float32),
                np.asarray(terminated_flags, dtype=np.float32),
                np.asarray(reward_offsets, dtype=np.float32),
            )
        )
        normalizer.update(np.asarray(observations), np.asarray(achieved_goals), desired_goal)

        if not is_rlpd and replay.size >= max(config.update_after, config.batch_size):
            decay = min(step / max(config.demo_fraction_decay_steps, 1), 1.0)
            demo_fraction = config.demo_fraction_start + decay * (
                config.demo_fraction_end - config.demo_fraction_start
            )
            for _ in range(spec.horizon * config.updates_per_step):
                metrics.append(update_agent())
        averaged = (
            {key: float(np.mean([metric[key] for metric in metrics])) for key in metrics[0]}
            if metrics
            else {}
        )
        elapsed = time.perf_counter() - started
        progress.write(
            {
                "step": step,
                "episode": episode_index,
                "replay_size": replay.size,
                "return": episode_return,
                "reward_offset_sum": float(np.sum(reward_offsets)),
                "success": float(info["is_success"]),
                "final_distance_m": float(
                    np.linalg.norm(observation["achieved_goal"] - desired_goal)
                ),
                "steps_per_second": spec.horizon / elapsed,
                "demo_fraction": demo_fraction,
                "critic_updates": agent.critic_updates if is_rlpd else "",
                "actor_updates": agent.actor_updates if is_rlpd else "",
                "lifted_with_contact": (
                    int(longest_lift >= 5) if "cube_gripper_contact" in info else ""
                ),
                "max_cube_height_m": info.get("max_cube_height_m", ""),
                **averaged,
            }
        )
        episode_index += 1

        if step >= next_checkpoint or step >= config.total_steps:
            _save_checkpoint(
                checkpoint,
                agent,
                replay,
                normalizer,
                config,
                step,
                episode_index,
                rng,
                demo_replay=demo_replay,
            )
            next_checkpoint += config.checkpoint_interval

        if step >= next_evaluation or step >= config.total_steps:
            evaluation = {
                "step": step,
                **evaluate_goal_env(
                    evaluation_env,
                    agent,
                    normalizer,
                    config.evaluation_episodes,
                    config.seed + 1_000_000,
                ),
            }
            evaluations.write(evaluation)
            if evaluation["success_rate"] > best_success_rate:
                best_success_rate = evaluation["success_rate"]
                _save_checkpoint(
                    best_checkpoint,
                    agent,
                    replay,
                    normalizer,
                    config,
                    step,
                    episode_index,
                    rng,
                    demo_replay=demo_replay,
                )
                best_evaluation_path.write_text(json.dumps(evaluation, indent=2) + "\n")
            next_evaluation += config.evaluation_interval

    return checkpoint
