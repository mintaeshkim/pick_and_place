"""The same vectorized GC-RLPD loop trains the state teacher and both camera actors."""

import csv
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch

from config import CONTROLLED_PLACEMENT, ORDERED_PLACEMENT, GoalSpec, TrainingConfig
from rl.policy import GoalNormalizer
from rl.replay import GoalEpisode, ReplayBuffer
from rl.rlpd import RLPDAgent

PLACEMENT_EVENTS = (
    "placement_failure",
    "release_tick",
    "landing_tick",
    "confirm_tick",
    "physics_elapsed_s",
)


def _checkpoint_rank(evaluation):
    placement = float(evaluation["success_rate"])
    lift = float(evaluation.get("lift_success_rate", 0.0))
    return placement, lift, int(evaluation["step"]) if placement == lift == 1.0 else 0


def train_loop(
    env: gym.vector.VectorEnv,
    evaluation_env: gym.Env,
    agent: RLPDAgent,
    spec: GoalSpec,
    run_dir: str | Path,
    config: TrainingConfig | None = None,
    resume: str | Path | None = None,
    demonstrations: Sequence[GoalEpisode] = (),
    *,
    teacher: Callable[[torch.Tensor], torch.Tensor] | None = None,
    started_at_unix_s: float | None = None,
) -> Path:
    """Collect transitions in parallel; train and evaluate one policy."""
    clock_start = time.perf_counter()
    elapsed_at_entry = time.time() - started_at_unix_s if started_at_unix_s is not None else 0.0
    config = config or TrainingConfig()
    if not demonstrations or config.batch_size % 2 or config.batch_size < 2:
        raise ValueError("RLPD needs demos and an even batch size")
    if env.autoreset_mode != gym.vector.AutoresetMode.DISABLED:
        raise ValueError("the collector must reset completed lanes explicitly")
    space = env.single_observation_space
    actor_space = space.spaces.get("actor") if isinstance(space, gym.spaces.Dict) else None
    actor_shapes = (
        {name: (field.shape, field.dtype) for name, field in actor_space.spaces.items()}
        if actor_space is not None
        else None
    )
    if teacher is not None and not actor_shapes:
        raise ValueError("the teacher is for visual actors only")
    critic_contacts = getattr(agent, "critic_finger_contacts", False)
    if critic_contacts != (
        isinstance(space, gym.spaces.Dict) and "finger_contacts" in space.spaces
    ):
        raise ValueError("environment and critic finger-contact modes differ")
    if agent.state_dim != spec.state_dim or agent.action_dim != spec.action_dim:
        raise ValueError("agent dimensions do not match the goal environment")

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    storage_device = agent.device if actor_shapes and agent.device.type == "cuda" else None

    def buffer(capacity, seed):
        return ReplayBuffer(
            spec.observation_dim,
            spec.goal_dim,
            spec.action_dim,
            spec.horizon,
            capacity,
            seed,
            actor_shapes=actor_shapes,
            storage_device=storage_device,
            critic_finger_contacts=critic_contacts,
        )

    replay = buffer(config.replay_capacity, config.seed)
    demo_replay = buffer(len(demonstrations) * spec.horizon, config.seed + 1)
    for episode in demonstrations:
        demo_replay.add_episode(episode)
    normalizer = GoalNormalizer(spec)
    rng = np.random.default_rng(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    step = episode_index = 0
    if resume is not None:
        step, episode_index = _load_checkpoint(resume, agent, replay, normalizer, rng, demo_replay)
    else:
        for demonstration in demonstrations:
            normalizer.update(
                demonstration.observations,
                demonstration.achieved_goals,
                demonstration.desired_goal,
            )

    rule = getattr(getattr(evaluation_env, "task", None), "placement_rule", None)
    progress, evaluations, timing, teacher_log = _open_logs(
        run_dir, teacher, rule == ORDERED_PLACEMENT, rule == CONTROLLED_PLACEMENT
    )
    next_checkpoint = (step // config.checkpoint_interval + 1) * config.checkpoint_interval
    next_evaluation = (step // config.evaluation_interval + 1) * config.evaluation_interval
    checkpoint = run_dir / "checkpoint.pt"
    best_checkpoint = run_dir / "best_checkpoint.pt"
    best_evaluation_path = run_dir / "best_evaluation.json"
    best_score = (-1.0, -1.0, 0)
    if best_evaluation_path.exists():
        best_score = _checkpoint_rank(json.loads(best_evaluation_path.read_text()))
    (run_dir / "training_config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    if resume is None:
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
        batch = sample_goal_batch(replay, demo_replay, config.batch_size, agent.device)
        targets = None
        if teacher is not None:
            with torch.no_grad():
                targets = teacher(batch["state"][: config.batch_size // 2])
        if getattr(agent, "visual_td", False):
            # Simulator state is retained for diagnostics/checkpoint compatibility, not learning.
            batch.pop("state")
            batch.pop("next_state")
        else:
            batch = normalizer.normalize_batch(batch)
        metrics = agent.update(
            batch, teacher_actions=targets, teacher_weight=1.0 if targets is not None else 0.0
        )
        if teacher is not None:
            metrics["teacher_weight"] = 1.0
        return metrics

    def save_and_evaluate() -> None:
        nonlocal next_checkpoint, next_evaluation, best_score
        if step >= next_checkpoint or step >= config.total_steps:
            _save_checkpoint(
                checkpoint, agent, replay, normalizer, config, step, episode_index, rng, demo_replay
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
            if started_at_unix_s is not None:
                elapsed = elapsed_at_entry + time.perf_counter() - clock_start
                timing.write(
                    {
                        **evaluation,
                        "elapsed_seconds": elapsed,
                        "transitions_per_second": step / elapsed,
                    }
                )
            score = _checkpoint_rank(evaluation)
            if score > best_score:
                best_score = score
                _save_checkpoint(
                    best_checkpoint,
                    agent,
                    replay,
                    normalizer,
                    config,
                    step,
                    episode_index,
                    rng,
                    demo_replay,
                )
                best_evaluation_path.write_text(json.dumps(evaluation, indent=2) + "\n")
            next_evaluation += config.evaluation_interval

    if step >= config.total_steps:
        return checkpoint
    num_envs = env.num_envs
    rollouts: dict[int, _Rollout] = {}

    def reset_lanes(mask):
        nonlocal episode_index
        seeds = [None] * num_envs
        indices = np.flatnonzero(mask)
        for offset, lane in enumerate(indices):
            seeds[lane] = config.seed + episode_index + offset
        observation, _ = env.reset(seed=seeds, options={"reset_mask": mask})
        for offset, lane in enumerate(indices):
            rollouts[lane] = _Rollout(
                episode_index + offset,
                _observation_slice(observation, lane),
            )
        episode_index += len(indices)
        return observation

    observation = reset_lanes(np.ones(num_envs, dtype=bool))
    metrics = []
    logged_step = step
    training_seconds = 0.0
    while step < config.total_steps:
        started = time.perf_counter()
        batch_steps = min(num_envs, config.total_steps - step)
        random_count = min(batch_steps, max(0, config.random_steps - step))
        actions = np.zeros((num_envs, spec.action_dim), dtype=np.float32)
        if random_count:
            actions[:random_count] = rng.uniform(-1, 1, (random_count, spec.action_dim))
        if random_count < batch_steps:
            lanes = slice(random_count, batch_steps)
            actions[lanes] = _act(agent, _observation_slice(observation, lanes), normalizer)
        observation, rewards, terminated, truncated, infos = env.step(actions)
        finished = terminated | truncated
        # Reset either way, but only true terminals mask the critic. On truncation this
        # observation is the last action's successor, captured before any hold/reset.
        for lane in range(batch_steps):
            rollouts[lane].append(
                _observation_slice(observation, lane),
                actions[lane],
                rewards[lane],
                terminated[lane],
                {key: values[lane] for key, values in infos.items() if not key.startswith("_")},
            )

        # UTD 1: update once per transition after warmup, before adding newly finished episodes.
        if replay.size >= config.batch_size:
            first_update = max(step, config.update_after) + 1
            for _ in range(first_update, step + batch_steps + 1):
                metrics.append(update_agent())
        step += batch_steps
        if step == config.total_steps:
            finished[:] = True

        completed = [rollouts[lane] for lane in np.flatnonzero(finished) if rollouts[lane].actions]
        for rollout in completed:
            episode = rollout.episode()
            replay.add_episode(episode)
            normalizer.update(episode.observations, episode.achieved_goals, episode.desired_goal)
        if step < config.total_steps and finished.any():
            observation = reset_lanes(finished)
        training_seconds += time.perf_counter() - started
        if completed:
            averaged = _mean_metrics(metrics)
            if teacher_log is not None:
                teacher_log.write({"step": step, **averaged})
            summary = {
                "step": step,
                "replay_size": replay.size,
                "steps_per_second": (step - logged_step) / training_seconds,
                "demo_fraction": 0.5,
                "critic_updates": agent.critic_updates,
                "actor_updates": agent.actor_updates,
                **averaged,
            }
            for rollout in completed:
                info = rollout.info
                progress.write(
                    {
                        **summary,
                        "episode": rollout.index,
                        "return": rollout.total_reward,
                        "reward_offset_sum": sum(rollout.offsets),
                        "success": float(info["is_success"]),
                        "final_distance_m": float(
                            np.linalg.norm(rollout.achieved_goals[-1] - rollout.goal)
                        ),
                        "lifted_with_contact": int(info.get("picked", False)),
                        "max_cube_height_m": info.get("max_cube_height_m", ""),
                        **{key: info[key] for key in PLACEMENT_EVENTS if key in info},
                        **{
                            key: info.get(key, "")
                            for key in (
                                "task_phase",
                                "aligned_at",
                                "grasped_at",
                                "lifted_at",
                                "carried_at",
                            )
                        },
                    }
                )
            logged_step, training_seconds, metrics = step, 0.0, []
        save_and_evaluate()
    return checkpoint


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


def _open_logs(run_dir, teacher, ordered=False, controlled=False):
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
            *(PLACEMENT_EVENTS if controlled else []),
            *(
                ["task_phase", "aligned_at", "grasped_at", "lifted_at", "carried_at"]
                if ordered
                else []
            ),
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
            *(["alignment_rate", "grasp_rate", "carry_rate"] if ordered else []),
        ],
    )
    timing = _CSVLogger(
        run_dir / "evaluation_time.csv",
        ["step", "elapsed_seconds", "transitions_per_second", "success_rate", "lift_success_rate"],
    )
    teacher_log = (
        _CSVLogger(run_dir / "teacher.csv", ["step", "teacher_weight", "teacher_mse"])
        if teacher is not None
        else None
    )
    return progress, evaluations, timing, teacher_log


def sample_goal_batch(replay, demo_replay, batch_size, device):
    """Online transitions first, demonstrations second; half of each per update."""
    online = replay.sample(batch_size // 2, device)
    demos = demo_replay.sample(batch_size // 2, device)
    return {key: torch.cat((online[key], demos[key])) for key in online}


def _observation_slice(observation, index):
    return {
        name: _observation_slice(value, index) if isinstance(value, dict) else value[index]
        for name, value in observation.items()
    }


class _Rollout:
    def __init__(self, index: int, observation: dict[str, Any]):
        self.index = index
        self.observations, self.achieved_goals = [], []
        self.actor_observations = {name: [] for name in observation.get("actor", {})}
        self.finger_contacts = [] if "finger_contacts" in observation else None
        self.goal = observation["desired_goal"].copy()
        self._record_observation(observation)
        self.actions, self.terminated, self.offsets, self.rewards = [], [], [], []
        self.total_reward = 0.0
        self.info: dict[str, Any] = {}

    def _record_observation(self, observation) -> None:
        self.observations.append(observation["observation"].copy())
        self.achieved_goals.append(observation["achieved_goal"].copy())
        if self.finger_contacts is not None:
            self.finger_contacts.append(observation["finger_contacts"].copy())
        for name, values in self.actor_observations.items():
            values.append(observation["actor"][name].copy())

    def append(self, observation, action, reward, terminated, info) -> None:
        self._record_observation(observation)
        self.actions.append(action)
        self.rewards.append(reward)
        self.terminated.append(terminated)
        self.offsets.append(info.get("reward_offset", 0.0))
        self.total_reward += float(reward)
        self.info = info

    def episode(self) -> GoalEpisode:
        return GoalEpisode(
            np.asarray(self.observations, dtype=np.float32),
            np.asarray(self.achieved_goals, dtype=np.float32),
            np.asarray(self.goal, dtype=np.float32),
            np.asarray(self.actions, dtype=np.float32),
            np.asarray(self.terminated, dtype=np.float32),
            np.asarray(self.offsets, dtype=np.float32),
            {name: np.stack(values) for name, values in self.actor_observations.items()} or None,
            rewards=np.asarray(self.rewards, dtype=np.float32),
            finger_contacts=np.stack(self.finger_contacts)
            if self.finger_contacts is not None
            else None,
        )


def _mean_metrics(metrics: list[dict[str, float]]) -> dict[str, float]:
    if not metrics:
        return {}
    return {key: float(np.mean([metric[key] for metric in metrics])) for key in metrics[0]}


def _act(agent, observation, normalizer, deterministic=False):
    if "actor" in observation:
        actor = observation["actor"]
        images = {key: value for key, value in actor.items() if key != "proprio"}
        return agent.act(actor["proprio"], deterministic=deterministic, **images)
    return agent.act(normalizer.state(observation), deterministic=deterministic)


def evaluate_goal_env(
    env: gym.Env,
    agent: RLPDAgent,
    normalizer: GoalNormalizer,
    episodes: int,
    seed: int,
) -> dict[str, float]:
    successes, distances, returns, lifts, reward_offsets = [], [], [], [], []
    aligned, grasped, carried = [], [], []
    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + episode)
        episode_return = 0.0
        offset_sum = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            action = _act(agent, observation, normalizer, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            episode_return += float(reward)
            offset_sum += float(info.get("reward_offset", 0.0))
        successes.append(float(info["is_success"]))
        distances.append(
            float(np.linalg.norm(observation["achieved_goal"] - observation["desired_goal"]))
        )
        returns.append(episode_return)
        reward_offsets.append(offset_sum)
        if "picked" in info:
            lifts.append(float(info["picked"]))
        if "aligned_at" in info:
            aligned.append(bool(info["aligned_at"]))
            grasped.append(bool(info["grasped_at"]))
            carried.append(bool(info["carried_at"]))
    result = {
        "episodes": float(episodes),
        "success_rate": float(np.mean(successes)),
        "mean_final_distance_m": float(np.mean(distances)),
        "mean_return": float(np.mean(returns)),
        "mean_reward_offset_sum": float(np.mean(reward_offsets)),
    }
    if lifts:
        result["lift_success_rate"] = float(np.mean(lifts))
    if aligned:
        result.update(
            alignment_rate=float(np.mean(aligned)),
            grasp_rate=float(np.mean(grasped)),
            carry_rate=float(np.mean(carried)),
        )
    return result


def _save_checkpoint(
    path: Path,
    agent: RLPDAgent,
    replay: ReplayBuffer,
    normalizer: GoalNormalizer,
    config: TrainingConfig,
    step: int,
    episode: int,
    rng: np.random.Generator,
    demo_replay: ReplayBuffer | None = None,
) -> None:
    payload = {
        "schema_version": 1,
        "stage": "online",
        "agent_type": type(agent).__name__,
        "step": step,
        "episode": episode,
        "config": asdict(config),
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


def _read_checkpoint(path: Path, agent: RLPDAgent, device: str | torch.device) -> dict[str, Any]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported goal-training checkpoint schema")
    if payload.get("stage", "online") != "online":
        raise ValueError("expected an online goal-training checkpoint")
    if payload.get("agent_type") != type(agent).__name__:
        raise ValueError("checkpoint agent type does not match the requested algorithm")
    return payload


def _load_checkpoint(
    path: str | Path,
    agent: RLPDAgent,
    replay: ReplayBuffer,
    normalizer: GoalNormalizer,
    rng: np.random.Generator,
    demo_replay: ReplayBuffer | None = None,
) -> tuple[int, int]:
    device = "cpu" if replay.actor_shapes else agent.device
    payload = _read_checkpoint(path, agent, device)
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
