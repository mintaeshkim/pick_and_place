"""Online GC-SAC rollout, logging, evaluation, and checkpointing."""

import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch

from so101_pick_place.curriculum import CurriculumManager
from so101_pick_place.evaluation import EvaluationTask, evaluate_policy
from so101_pick_place.normalization import PolicyCodec
from so101_pick_place.replay import ReplayBuffer, sample_mixed
from so101_pick_place.sac import SACAgent


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    total_steps: int = 1_000_000
    replay_capacity: int = 1_000_000
    success_replay_capacity: int = 100_000
    success_batch_fraction: float = 0.25
    batch_size: int = 256
    random_steps: int = 50_000
    random_action_hold_steps: int = 30
    update_after: int = 1_000
    updates_per_step: int = 1
    checkpoint_interval: int = 50_000
    evaluation_interval: int = 50_000
    evaluation_task_count: int = 5
    evaluation_trials: int = 1
    seed: int = 0


class CSVLogger:
    def __init__(self, path: Path, fields: list[str]):
        self.path, self.fields = path, fields
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, row: dict[str, Any]) -> None:
        new_file = not self.path.exists() or self.path.stat().st_size == 0
        with self.path.open("a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=self.fields)
            if new_file:
                writer.writeheader()
            writer.writerow({field: row.get(field, "") for field in self.fields})


def save_checkpoint(
    path: Path,
    agent: SACAgent,
    replay: ReplayBuffer,
    success_replay: ReplayBuffer,
    step: int,
    episode: int,
    action_rng: np.random.Generator,
    curriculum: CurriculumManager | None = None,
) -> None:
    payload = {
        "schema_version": 3,
        "step": step,
        "episode": episode,
        "agent": agent.state_dict(),
        "replay": replay.state_dict(),
        "success_replay": success_replay.state_dict(),
        "action_rng": action_rng.bit_generator.state,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "curriculum": curriculum.state_dict() if curriculum is not None else None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(
    path: str | Path,
    agent: SACAgent,
    replay: ReplayBuffer,
    success_replay: ReplayBuffer,
    action_rng: np.random.Generator,
    curriculum: CurriculumManager | None = None,
) -> tuple[int, int]:
    payload = torch.load(path, map_location=agent.device, weights_only=False)
    agent.load_state_dict(payload["agent"])
    replay.load_state_dict(payload["replay"])
    if payload.get("success_replay") is not None:
        success_replay.load_state_dict(payload["success_replay"])
    action_rng.bit_generator.state = payload["action_rng"]
    torch.set_rng_state(payload["torch_rng"].cpu())
    if torch.cuda.is_available() and payload.get("cuda_rng") is not None:
        torch.cuda.set_rng_state_all([state.cpu() for state in payload["cuda_rng"]])
    saved_curriculum = payload.get("curriculum")
    if saved_curriculum is not None and curriculum is None:
        raise ValueError("adaptive curriculum checkpoint requires an adaptive curriculum run")
    if saved_curriculum is not None:
        curriculum.load_state_dict(saved_curriculum)
    return int(payload["step"]), int(payload["episode"])


def train(
    env: gym.Env,
    evaluation_env: gym.Env,
    agent: SACAgent,
    codec: PolicyCodec,
    tasks: list[EvaluationTask],
    run_dir: str | Path,
    config: TrainingConfig | None = None,
    resume: str | Path | None = None,
    curriculum: CurriculumManager | None = None,
) -> Path:
    config = config or TrainingConfig()
    if (
        config.total_steps < 1
        or config.batch_size < 1
        or config.updates_per_step < 1
        or config.random_action_hold_steps < 1
    ):
        raise ValueError("training, batch, update, and random-action hold counts must be positive")
    if config.replay_capacity < config.batch_size:
        raise ValueError("replay capacity must be at least one batch")
    if config.success_replay_capacity < 1:
        raise ValueError("success replay capacity must be positive")
    if not 0 <= config.success_batch_fraction <= 1:
        raise ValueError("success replay fraction must be between zero and one")
    if (
        min(
            config.random_steps,
            config.update_after,
            config.checkpoint_interval,
            config.evaluation_interval,
        )
        < 0
    ):
        raise ValueError("training intervals cannot be negative")
    if config.evaluation_task_count < 1 or config.evaluation_trials < 1:
        raise ValueError("evaluation task count and trials must be positive")
    history_length = getattr(getattr(env, "encoder", None), "length", None)
    if history_length is None or env.observation_space["state"].shape != (agent.state_dim,):
        raise ValueError("training environment history does not match the agent")
    if evaluation_env.observation_space["state"].shape != (agent.state_dim,):
        raise ValueError("evaluation environment does not match the agent")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    replay = ReplayBuffer(
        agent.state_dim,
        agent.action_dim,
        config.replay_capacity,
        config.seed,
    )
    success_replay = ReplayBuffer(
        agent.state_dim,
        agent.action_dim,
        config.success_replay_capacity,
        config.seed + 1,
    )
    action_rng = np.random.default_rng(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    step = episode = 0
    if resume is not None:
        step, episode = load_checkpoint(
            resume, agent, replay, success_replay, action_rng, curriculum
        )
        if step >= config.total_steps:
            raise ValueError("resumed checkpoint has already reached total steps")
    if curriculum is not None:
        curriculum.apply(env)

    episode_logger = CSVLogger(
        run_dir / "progress.csv",
        [
            "step",
            "episode",
            "stage",
            "curriculum_phase",
            "phase_episode",
            "target_episodes",
            "target_success_rate",
            "success_replay_size",
            "success_batch_fraction",
            "return",
            "length",
            "success",
            "placement_error_m",
            "safety_interventions",
            "steps_per_second",
            "critic_loss",
            "actor_loss",
            "alpha",
            "mean_q",
        ],
    )
    curriculum_logger = CSVLogger(
        run_dir / "curriculum.csv",
        [
            "step",
            "episode",
            "previous_phase",
            "current_phase",
            "target_stage",
            "target_episodes",
            "target_success_rate",
        ],
    )
    if curriculum is not None:
        schedule_path = run_dir / "curriculum_config.json"
        if not schedule_path.exists():
            schedule_path.write_text(
                json.dumps([asdict(phase) for phase in curriculum.phases], indent=2) + "\n"
            )
        if not curriculum_logger.path.exists():
            curriculum_logger.write(
                {
                    "step": step,
                    "episode": episode,
                    "current_phase": curriculum.phase.name,
                    "target_stage": curriculum.phase.target_stage or "",
                }
            )
    evaluation_logger = CSVLogger(
        run_dir / "evaluation.csv",
        [
            "step",
            "episodes",
            "success_rate",
            "median_placement_error_m",
            "p95_placement_error_m",
            "mean_success_time_s",
            "successes_per_minute",
            "safety_interventions",
        ],
    )
    next_checkpoint = (
        ((step // config.checkpoint_interval) + 1) * config.checkpoint_interval
        if config.checkpoint_interval
        else config.total_steps
    )
    next_evaluation = (
        ((step // config.evaluation_interval) + 1) * config.evaluation_interval
        if config.evaluation_interval
        else config.total_steps + 1
    )
    last_checkpoint: Path | None = None

    while step < config.total_steps:
        phase_name = curriculum.phase.name if curriculum is not None else "fixed"
        phase_episode = curriculum.phase_episodes + 1 if curriculum is not None else episode + 1
        observation, reset_info = env.reset(seed=config.seed + episode)
        state = observation["state"]
        episode_return = 0.0
        episode_steps = safety_interventions = 0
        metrics: list[dict[str, float]] = []
        episode_transitions: list[tuple[np.ndarray, np.ndarray, float, np.ndarray, bool]] = []
        random_action: np.ndarray | None = None
        random_action_steps = 0
        started = time.perf_counter()
        terminated = truncated = False

        while not (terminated or truncated) and step < config.total_steps:
            if step < config.random_steps:
                if random_action_steps == 0:
                    random_action = action_rng.uniform(-1.0, 1.0, agent.action_dim).astype(
                        np.float32
                    )
                    random_action_steps = config.random_action_hold_steps
                action = random_action
                random_action_steps -= 1
            else:
                action = agent.act(state)
            next_observation, reward, terminated, truncated, info = env.step(action)
            next_state = next_observation["state"]
            replay.add(state, action, reward, next_state, terminated)
            episode_transitions.append(
                (state.copy(), action.copy(), reward, next_state.copy(), terminated)
            )
            state = next_state
            step += 1
            episode_steps += 1
            episode_return += reward
            safety_interventions += int(info.get("safety_intervened", False))

            if replay.size >= max(config.update_after, config.batch_size):
                for _ in range(config.updates_per_step):
                    batch = sample_mixed(
                        replay,
                        success_replay,
                        config.batch_size,
                        config.success_batch_fraction,
                        agent.device,
                    )
                    metrics.append(agent.update(batch))

        elapsed = time.perf_counter() - started
        averaged = (
            {key: float(np.mean([metric[key] for metric in metrics])) for key in metrics[0]}
            if metrics
            else {}
        )
        if info["is_success"]:
            for transition_value in episode_transitions:
                success_replay.add(*transition_value)
        transition = (
            curriculum.record(reset_info["curriculum_stage"], bool(info["is_success"]))
            if curriculum is not None
            else None
        )
        if transition is not None:
            curriculum.apply(env)
            curriculum_logger.write(
                {
                    "step": step,
                    "episode": episode,
                    "previous_phase": transition.previous,
                    "current_phase": transition.current,
                    "target_stage": transition.target_stage,
                    "target_episodes": transition.episodes,
                    "target_success_rate": transition.success_rate,
                }
            )
        target_episodes = (
            transition.episodes
            if transition is not None
            else len(curriculum.target_history)
            if curriculum is not None
            else ""
        )
        target_success_rate = (
            transition.success_rate
            if transition is not None
            else curriculum.success_rate
            if curriculum is not None
            else ""
        )
        episode_logger.write(
            {
                "step": step,
                "episode": episode,
                "stage": reset_info["curriculum_stage"],
                "curriculum_phase": phase_name,
                "phase_episode": phase_episode,
                "target_episodes": target_episodes,
                "target_success_rate": target_success_rate,
                "success_replay_size": success_replay.size,
                "success_batch_fraction": (
                    config.success_batch_fraction if success_replay.size else 0.0
                ),
                "return": episode_return,
                "length": episode_steps,
                "success": int(info["is_success"]),
                "placement_error_m": info["placement_error_m"],
                "safety_interventions": safety_interventions,
                "steps_per_second": episode_steps / elapsed,
                **averaged,
            }
        )
        episode += 1

        if step >= next_evaluation or step >= config.total_steps:
            selected_tasks = tasks[: config.evaluation_task_count]
            report = evaluate_policy(
                evaluation_env,
                lambda value: agent.act(value["state"], deterministic=True),
                selected_tasks,
                config.evaluation_trials,
            )
            report.save(run_dir / f"evaluation_{step:09d}.json")
            evaluation_logger.write({"step": step, **report.summary})
            next_evaluation += config.evaluation_interval

        if step >= next_checkpoint or step >= config.total_steps:
            last_checkpoint = run_dir / f"checkpoint_{step:09d}.pt"
            save_checkpoint(
                last_checkpoint,
                agent,
                replay,
                success_replay,
                step,
                episode,
                action_rng,
                curriculum,
            )
            agent.export_policy(run_dir / f"policy_{step:09d}.pt", codec, history_length)
            next_checkpoint += config.checkpoint_interval

    if last_checkpoint is None:
        raise RuntimeError("training ended without a checkpoint")
    (run_dir / "training_config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    return last_checkpoint
