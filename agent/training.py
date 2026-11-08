"""Shared online SAC training for fixed-horizon goal environments."""

import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch

from agent.goal import GoalNormalizer, GoalSpec
from agent.replay import FutureGoalReplayBuffer, GoalEpisode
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


def evaluate_goal_env(
    env: gym.Env,
    agent: SACAgent,
    normalizer: GoalNormalizer,
    episodes: int,
    seed: int,
) -> dict[str, float]:
    successes, distances, returns = [], [], []
    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + episode)
        episode_return = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            action = agent.act(normalizer.state(observation), deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            episode_return += float(reward)
        successes.append(float(info["is_success"]))
        distances.append(
            float(np.linalg.norm(observation["achieved_goal"] - observation["desired_goal"]))
        )
        returns.append(episode_return)
    return {
        "episodes": float(episodes),
        "success_rate": float(np.mean(successes)),
        "mean_final_distance_m": float(np.mean(distances)),
        "mean_return": float(np.mean(returns)),
    }


def _save_checkpoint(
    path: Path,
    agent: SACAgent,
    replay: FutureGoalReplayBuffer,
    normalizer: GoalNormalizer,
    config: GoalTrainingConfig,
    step: int,
    episode: int,
    rng: np.random.Generator,
) -> None:
    payload = {
        "schema_version": 1,
        "step": step,
        "episode": episode,
        "config": asdict(config),
        "agent": agent.state_dict(),
        "replay": replay.state_dict(),
        "normalizer": normalizer.state_dict(),
        "rng": rng.bit_generator.state,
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
) -> tuple[int, int]:
    payload = torch.load(path, map_location=agent.device, weights_only=False)
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported goal-training checkpoint schema")
    agent.load_state_dict(payload["agent"])
    replay.load_state_dict(payload["replay"])
    normalizer.load_state_dict(payload["normalizer"])
    rng.bit_generator.state = payload["rng"]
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
) -> Path:
    config = config or GoalTrainingConfig()
    counts = (
        config.total_steps,
        config.replay_capacity,
        config.batch_size,
        config.updates_per_step,
        config.evaluation_episodes,
    )
    if min(counts) < 1 or min(config.random_steps, config.update_after, config.future_k) < 0:
        raise ValueError("goal-training counts are invalid")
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
    normalizer = GoalNormalizer(spec)
    rng = np.random.default_rng(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    step = episode_index = 0
    if resume is not None:
        step, episode_index = _load_checkpoint(resume, agent, replay, normalizer, rng)

    progress = _CSVLogger(
        run_dir / "progress.csv",
        [
            "step",
            "episode",
            "replay_size",
            "return",
            "success",
            "final_distance_m",
            "steps_per_second",
            "critic_loss",
            "actor_loss",
            "alpha",
            "mean_q",
        ],
    )
    evaluations = _CSVLogger(
        run_dir / "evaluation.csv",
        ["step", "episodes", "success_rate", "mean_final_distance_m", "mean_return"],
    )
    next_checkpoint = (step // config.checkpoint_interval + 1) * config.checkpoint_interval
    next_evaluation = (step // config.evaluation_interval + 1) * config.evaluation_interval
    checkpoint = run_dir / "checkpoint.pt"

    while step < config.total_steps:
        observation, _ = env.reset(seed=config.seed + episode_index)
        observations = [np.asarray(observation["observation"])]
        achieved_goals = [np.asarray(observation["achieved_goal"])]
        desired_goal = np.asarray(observation["desired_goal"], dtype=np.float32)
        actions, terminated_flags = [], []
        episode_return = 0.0
        started = time.perf_counter()
        info: dict[str, Any] = {}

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
            episode_return += float(reward)
            step += 1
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
            )
        )
        normalizer.update(np.asarray(observations), np.asarray(achieved_goals), desired_goal)

        metrics = []
        if replay.size >= max(config.update_after, config.batch_size):
            for _ in range(spec.horizon * config.updates_per_step):
                batch = replay.sample(config.batch_size, agent.device)
                metrics.append(agent.update(normalizer.normalize_batch(batch)))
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
                "success": float(info["is_success"]),
                "final_distance_m": float(
                    np.linalg.norm(observation["achieved_goal"] - desired_goal)
                ),
                "steps_per_second": spec.horizon / elapsed,
                **averaged,
            }
        )
        episode_index += 1

        if step >= next_evaluation or step >= config.total_steps:
            evaluations.write(
                {
                    "step": step,
                    **evaluate_goal_env(
                        evaluation_env,
                        agent,
                        normalizer,
                        config.evaluation_episodes,
                        config.seed + 1_000_000,
                    ),
                }
            )
            next_evaluation += config.evaluation_interval

        if step >= next_checkpoint or step >= config.total_steps:
            _save_checkpoint(
                checkpoint, agent, replay, normalizer, config, step, episode_index, rng
            )
            next_checkpoint += config.checkpoint_interval

    (run_dir / "training_config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    return checkpoint
