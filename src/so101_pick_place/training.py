"""Online goal-conditioned SAC with future-goal hindsight replay."""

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
from so101_pick_place.replay import EpisodeTransition, ReplayBuffer, add_episode_with_hindsight
from so101_pick_place.sac import SACAgent


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    total_steps: int = 1_000_000
    replay_capacity: int = 1_000_000
    future_k: int = 4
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
    step: int,
    episode: int,
    rng: np.random.Generator,
    curriculum: CurriculumManager | None = None,
) -> None:
    payload = {
        "schema_version": 7,
        "step": step,
        "episode": episode,
        "agent": agent.state_dict(),
        "replay": replay.state_dict(),
        "rng": rng.bit_generator.state,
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
    rng: np.random.Generator,
    curriculum: CurriculumManager | None = None,
) -> tuple[int, int]:
    payload = torch.load(path, map_location=agent.device, weights_only=False)
    if payload.get("schema_version") != 7:
        raise ValueError("checkpoint predates the Cartesian-action contract")
    agent.load_state_dict(payload["agent"])
    replay.load_state_dict(payload["replay"])
    rng.bit_generator.state = payload["rng"]
    torch.set_rng_state(payload["torch_rng"].cpu())
    if torch.cuda.is_available() and payload.get("cuda_rng") is not None:
        torch.cuda.set_rng_state_all([state.cpu() for state in payload["cuda_rng"]])
    saved_curriculum = payload.get("curriculum")
    if saved_curriculum is not None and curriculum is None:
        raise ValueError("curriculum checkpoint requires a curriculum run")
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
    counts = (
        config.total_steps,
        config.batch_size,
        config.updates_per_step,
        config.random_action_hold_steps,
        config.evaluation_task_count,
        config.evaluation_trials,
    )
    if min(counts) < 1 or config.future_k < 0:
        raise ValueError("training counts must be positive and future_k non-negative")
    if config.replay_capacity < config.batch_size:
        raise ValueError("replay capacity must be at least one batch")
    if min(config.random_steps, config.update_after) < 0:
        raise ValueError("training thresholds cannot be negative")
    history_length = getattr(getattr(env, "encoder", None), "length", None)
    if history_length is None or env.observation_space["state"].shape != (agent.state_dim,):
        raise ValueError("training environment history does not match the agent")
    if evaluation_env.observation_space["state"].shape != (agent.state_dim,):
        raise ValueError("evaluation environment does not match the agent")

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    replay = ReplayBuffer(agent.state_dim, agent.action_dim, config.replay_capacity, config.seed)
    rng = np.random.default_rng(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    step = episode = 0
    if resume is not None:
        step, episode = load_checkpoint(resume, agent, replay, rng, curriculum)
        if step >= config.total_steps:
            raise ValueError("resumed checkpoint has already reached total steps")
    if curriculum is not None:
        curriculum.apply(env)

    episode_logger = CSVLogger(
        run_dir / "progress.csv",
        [
            "step",
            "episode",
            "reset_stage",
            "curriculum_phase",
            "target_success_rate",
            "replay_size",
            "hindsight_transitions",
            "return",
            "length",
            "success",
            "lifted",
            "lifted_with_contact",
            "airborne_steps",
            "contact_airborne_steps",
            "max_cube_height_m",
            "minimum_goal_distance_m",
            "final_goal_distance_m",
            "safety_interventions",
            "joint_limit_interventions",
            "fk_safety_interventions",
            "steps_per_second",
            "critic_loss",
            "actor_loss",
            "alpha",
            "mean_q",
        ],
    )
    evaluation_logger = CSVLogger(
        run_dir / "evaluation.csv",
        [
            "step",
            "episodes",
            "successes",
            "success_rate",
            "median_goal_distance_m",
            "p95_goal_distance_m",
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

    if curriculum is not None:
        path = run_dir / "curriculum_config.json"
        if not path.exists():
            path.write_text(
                json.dumps([asdict(phase) for phase in curriculum.phases], indent=2) + "\n"
            )

    while step < config.total_steps:
        phase_name = curriculum.phase.name if curriculum is not None else "none"
        observation, reset_info = env.reset(seed=config.seed + episode)
        state = observation["state"]
        transitions: list[EpisodeTransition] = []
        episode_return = 0.0
        episode_steps = safety_interventions = 0
        joint_limit_interventions = fk_safety_interventions = 0
        airborne_steps = contact_airborne_steps = 0
        episode_success = episode_lifted = episode_lifted_with_contact = False
        minimum_distance = float(reset_info["goal_distance_m"])
        started = time.perf_counter()
        terminated = truncated = False
        random_action: np.ndarray | None = None
        random_action_steps = 0

        while not (terminated or truncated) and step < config.total_steps:
            if step < config.random_steps:
                if random_action_steps == 0:
                    random_action = rng.uniform(-1.0, 1.0, agent.action_dim).astype(np.float32)
                    random_action_steps = config.random_action_hold_steps
                action = random_action
                random_action_steps -= 1
            else:
                action = agent.act(state)
            next_observation, reward, terminated, truncated, info = env.step(action)
            next_state = next_observation["state"]
            transitions.append(
                EpisodeTransition(
                    state.copy(),
                    action.copy(),
                    reward,
                    next_state.copy(),
                    terminated,
                    np.asarray(info["cube_position_true_m"]).copy(),
                )
            )
            state = next_state
            step += 1
            episode_steps += 1
            episode_return += reward
            episode_success |= bool(info["is_success"])
            airborne = bool(
                info["cube_position_true_m"][2] > 2.0 * env.unwrapped.task.table_goal_height_m
            )
            episode_lifted |= airborne
            episode_lifted_with_contact |= airborne and bool(info["cube_gripper_contact"])
            airborne_steps += int(airborne)
            contact_airborne_steps += int(airborne and info["cube_gripper_contact"])
            minimum_distance = min(minimum_distance, float(info["goal_distance_m"]))
            safety_interventions += int(info.get("safety_intervened", False))
            joint_limit_interventions += int(info.get("joint_limit_intervened", False))
            fk_safety_interventions += int(info.get("fk_safety_intervened", False))

        hindsight_count = add_episode_with_hindsight(
            replay,
            transitions,
            config.future_k,
            rng,
            codec.normalize_goal,
            env.unwrapped.compute_reward,
        )
        metrics = []
        if replay.size >= max(config.update_after, config.batch_size):
            for _ in range(episode_steps * config.updates_per_step):
                metrics.append(agent.update(replay.sample(config.batch_size, agent.device)))
        averaged = (
            {key: float(np.mean([metric[key] for metric in metrics])) for key in metrics[0]}
            if metrics
            else {}
        )
        elapsed = time.perf_counter() - started
        if curriculum is not None:
            changed = curriculum.record(reset_info["reset_stage"], episode_success)
            if changed:
                curriculum.apply(env)
        episode_logger.write(
            {
                "step": step,
                "episode": episode,
                "reset_stage": reset_info["reset_stage"],
                "curriculum_phase": phase_name,
                "target_success_rate": (curriculum.success_rate if curriculum is not None else ""),
                "replay_size": replay.size,
                "hindsight_transitions": hindsight_count,
                "return": episode_return,
                "length": episode_steps,
                "success": int(episode_success),
                "lifted": int(episode_lifted),
                "lifted_with_contact": int(episode_lifted_with_contact),
                "airborne_steps": airborne_steps,
                "contact_airborne_steps": contact_airborne_steps,
                "max_cube_height_m": info["max_cube_height_m"],
                "minimum_goal_distance_m": minimum_distance,
                "final_goal_distance_m": info["goal_distance_m"],
                "safety_interventions": safety_interventions,
                "joint_limit_interventions": joint_limit_interventions,
                "fk_safety_interventions": fk_safety_interventions,
                "steps_per_second": episode_steps / elapsed,
                **averaged,
            }
        )
        episode += 1

        if step >= next_evaluation or step >= config.total_steps:
            report = evaluate_policy(
                evaluation_env,
                lambda value: agent.act(value["state"], deterministic=True),
                tasks[: config.evaluation_task_count],
                config.evaluation_trials,
            )
            report.save(run_dir / f"evaluation_{step:09d}.json")
            evaluation_logger.write({"step": step, **report.summary})
            next_evaluation += config.evaluation_interval

        if step >= next_checkpoint or step >= config.total_steps:
            last_checkpoint = run_dir / f"checkpoint_{step:09d}.pt"
            save_checkpoint(last_checkpoint, agent, replay, step, episode, rng, curriculum)
            agent.export_policy(run_dir / f"policy_{step:09d}.pt", codec, history_length)
            next_checkpoint += config.checkpoint_interval

    if last_checkpoint is None:
        raise RuntimeError("training ended without a checkpoint")
    (run_dir / "training_config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    return last_checkpoint
