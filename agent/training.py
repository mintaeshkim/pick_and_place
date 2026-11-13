"""Shared online SAC and RLPD training for goal environments."""

import csv
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from math import ceil
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch

from agent.goal import GoalNormalizer, GoalSpec, goal_policy_state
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
    seed: int = 0


@dataclass(frozen=True, slots=True)
class TeacherRegularization:
    action: Callable[[torch.Tensor], torch.Tensor]
    initial_weight: float
    start_step: int = 0
    end_step: int | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.initial_weight) or self.initial_weight <= 0:
            raise ValueError("teacher weight must be positive and finite")
        if self.end_step is None:
            if self.start_step != 0:
                raise ValueError("teacher decay start requires an end step")
        elif not 0 <= self.start_step < self.end_step:
            raise ValueError("teacher decay requires an increasing step range")

    def weight_at(self, step: int) -> float:
        if self.end_step is None:
            return self.initial_weight
        remaining = (self.end_step - step) / (self.end_step - self.start_step)
        return self.initial_weight * min(1.0, max(0.0, remaining))


@dataclass(frozen=True, slots=True)
class JumpStart:
    action: Callable[[torch.Tensor], torch.Tensor]
    guide_steps: int
    decay_start: int
    decay_end: int

    def __post_init__(self) -> None:
        if self.guide_steps < 1 or not 0 <= self.decay_start < self.decay_end:
            raise ValueError("JSRL requires positive guide steps and an increasing decay range")

    def guide_limit(self, step: int, horizon: int) -> int:
        if step < self.decay_start:
            return horizon - 1
        fraction = max(0.0, (self.decay_end - step) / (self.decay_end - self.decay_start))
        return min(horizon - 1, ceil(self.guide_steps * fraction))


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


def _observation_slice(observation, index):
    return {
        name: _observation_slice(value, index) if isinstance(value, dict) else value[index]
        for name, value in observation.items()
    }


class _Rollout:
    def __init__(self, index: int, observation: dict[str, Any], guide_limit: int = 0):
        self.index = index
        self.guide_limit = guide_limit
        self.guide_steps = 0
        self.lifted_by_guide = False
        self.observations, self.achieved_goals = [], []
        self.actor_observations = {name: [] for name in observation.get("actor", {})}
        self.goal = observation["desired_goal"].copy()
        self._record_observation(observation)
        self.actions, self.terminated, self.offsets = [], [], []
        self.total_reward = 0.0
        self.streak = self.longest_lift = 0
        self.info: dict[str, Any] = {}

    @property
    def guiding(self) -> bool:
        return len(self.actions) < self.guide_limit and not self.lifted_by_guide

    def _record_observation(self, observation) -> None:
        self.observations.append(observation["observation"].copy())
        self.achieved_goals.append(observation["achieved_goal"].copy())
        for name, values in self.actor_observations.items():
            values.append(observation["actor"][name].copy())

    def append(self, observation, action, reward, terminated, info) -> None:
        if self.guiding:
            self.guide_steps += 1
            self.lifted_by_guide = bool(info["picked"])
        self._record_observation(observation)
        self.actions.append(action)
        self.terminated.append(terminated)
        self.offsets.append(info.get("reward_offset", 0.0))
        self.total_reward += float(reward)
        self.streak = _lift_streak(info, self.streak)
        self.longest_lift = max(self.longest_lift, self.streak)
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
        )


def _mean_metrics(metrics: list[dict[str, float]]) -> dict[str, float]:
    if not metrics:
        return {}
    return {key: float(np.mean([metric[key] for metric in metrics])) for key in metrics[0]}


def _act(agent, observation, normalizer, deterministic=False):
    if "actor" in observation:
        actor = observation["actor"]
        return agent.act(actor["proprio"], deterministic=deterministic, rgb=actor["rgb"])
    return agent.act(normalizer.state(observation), deterministic=deterministic)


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
            action = _act(agent, observation, normalizer, deterministic=True)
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
            lifts.append(float(info.get("picked", longest >= 5)))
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
    demo_replay: FutureGoalReplayBuffer | None = None,
) -> None:
    payload = {
        "schema_version": 1,
        "stage": "online",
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
    device = "cpu" if replay.actor_shapes else agent.device
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported goal-training checkpoint schema")
    if payload.get("stage", "online") != "online":
        raise ValueError("--resume requires an online checkpoint")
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
    env: gym.Env | gym.vector.VectorEnv,
    evaluation_env: gym.Env,
    agent: SACAgent,
    spec: GoalSpec,
    run_dir: str | Path,
    config: GoalTrainingConfig | None = None,
    resume: str | Path | None = None,
    demonstrations: Sequence[GoalEpisode] = (),
    *,
    teacher: TeacherRegularization | None = None,
    jump_start: JumpStart | None = None,
    save_best_checkpoint: bool = True,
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
    if min(counts) < 1 or min(config.random_steps, config.update_after, config.future_k) < 0:
        raise ValueError("goal-training counts are invalid")
    if is_rlpd and (not demonstrations or config.updates_per_step != 1 or config.batch_size % 2):
        raise ValueError(
            "RLPD requires demonstrations, an even batch, and one actor update per step"
        )
    if demonstrations and not is_rlpd:
        raise ValueError("demonstrations require RLPD")
    parallel = isinstance(env, gym.vector.VectorEnv)
    if parallel and (not is_rlpd or env.autoreset_mode != gym.vector.AutoresetMode.DISABLED):
        raise ValueError("parallel collection requires RLPD and explicit environment resets")
    space = getattr(env, "single_observation_space" if parallel else "observation_space", None)
    actor_space = space.spaces.get("actor") if isinstance(space, gym.spaces.Dict) else None
    actor_shapes = (
        {name: (field.shape, field.dtype) for name, field in actor_space.spaces.items()}
        if actor_space is not None
        else None
    )
    if teacher is not None and (not is_rlpd or not actor_shapes):
        raise ValueError("teacher regularization requires visual RLPD")
    if jump_start is not None and (not parallel or not actor_shapes or not spec.terminal_success):
        raise ValueError("lift-based JSRL requires a vectorized visual placement environment")
    demo_fraction = 0.5 if is_rlpd else 0.0
    if not spec.terminal_success and config.total_steps % spec.horizon:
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
        terminal_success=spec.terminal_success,
        actor_shapes=actor_shapes,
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
            terminal_success=spec.terminal_success,
            actor_shapes=actor_shapes,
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
    teacher_log = (
        _CSVLogger(run_dir / "teacher.csv", ["step", "teacher_weight", "teacher_mse"])
        if teacher is not None else None
    )
    jsrl_log = (
        _CSVLogger(
            run_dir / "jsrl.csv",
            [
                "step", "episode", "guide_limit", "teacher_steps", "actor_steps",
                "lifted_at_handoff", "success",
            ],
        )
        if jump_start is not None else None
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

    def update_agent(transition_step: int) -> dict[str, float]:
        batch = sample_goal_batch(
            replay,
            demo_replay,
            config.batch_size,
            demo_fraction,
            agent.config.utd_ratio if is_rlpd else 1,
            agent.device,
        )
        if teacher is None:
            return agent.update(normalizer.normalize_batch(batch))
        weight = teacher.weight_at(transition_step)
        targets = None
        if weight > 0:
            online_count = config.batch_size - round(config.batch_size * demo_fraction)
            actor_states = batch["state"][-config.batch_size :][:online_count]
            with torch.no_grad():
                targets = teacher.action(actor_states)
        metrics = agent.update(
            normalizer.normalize_batch(batch), teacher_actions=targets, teacher_weight=weight
        )
        return {"teacher_weight": weight, "teacher_mse": 0.0, **metrics}

    def save_and_evaluate() -> None:
        nonlocal next_checkpoint, next_evaluation, best_success_rate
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
            if evaluation["success_rate"] > best_success_rate:
                best_success_rate = evaluation["success_rate"]
                if save_best_checkpoint:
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

    if parallel and step < config.total_steps:
        # Each worker has its own simulator and episode. Only completed trajectories enter replay.
        num_envs = env.num_envs
        rollouts: dict[int, _Rollout] = {}

        def reset_lanes(mask):
            nonlocal episode_index
            seeds = [None] * num_envs
            indices = np.flatnonzero(mask)
            for offset, lane in enumerate(indices):
                seeds[lane] = config.seed + episode_index + offset
            observation, _ = env.reset(seed=seeds, options={"reset_mask": mask})
            guide_limit = jump_start.guide_limit(step, spec.horizon) if jump_start else 0
            for offset, lane in enumerate(indices):
                rollouts[lane] = _Rollout(
                    episode_index + offset,
                    _observation_slice(observation, lane),
                    guide_limit,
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
            actions = np.zeros((num_envs, spec.action_dim), dtype=np.float32)
            if jump_start is not None:
                guiding = np.array([rollouts[lane].guiding for lane in range(batch_steps)])
                teacher_lanes = np.flatnonzero(guiding)
                actor_lanes = np.flatnonzero(~guiding)
                if teacher_lanes.size:
                    observed_state = {
                        key: observation[key][teacher_lanes]
                        for key in ("observation", "desired_goal")
                    }
                    state = torch.as_tensor(
                        goal_policy_state(observed_state, spec), device=agent.device
                    )
                    with torch.no_grad():
                        actions[teacher_lanes] = jump_start.action(state).cpu().numpy()
                if actor_lanes.size:
                    actions[actor_lanes] = _act(
                        agent, _observation_slice(observation, actor_lanes), normalizer
                    )
            else:
                random_count = min(batch_steps, max(0, config.random_steps - step))
                if random_count:
                    actions[:random_count] = rng.uniform(-1, 1, (random_count, spec.action_dim))
                if random_count < batch_steps:
                    lanes = slice(random_count, batch_steps)
                    actions[lanes] = _act(agent, _observation_slice(observation, lanes), normalizer)
            observation, rewards, terminated, truncated, infos = env.step(actions)
            finished = terminated | truncated
            for lane in range(batch_steps):
                rollouts[lane].append(
                    _observation_slice(observation, lane),
                    actions[lane],
                    rewards[lane],
                    terminated[lane],
                    {key: values[lane] for key, values in infos.items() if not key.startswith("_")},
                )

            # Update once per collected transition after warmup, with the same UTD as serial.
            if replay.size >= config.batch_size:
                first_update = max(step, config.update_after) + 1
                for transition_step in range(first_update, step + batch_steps + 1):
                    metrics.append(update_agent(transition_step))
            step += batch_steps
            if step == config.total_steps:
                finished[:] = True

            completed = [
                rollouts[lane] for lane in np.flatnonzero(finished) if rollouts[lane].actions
            ]
            for rollout in completed:
                episode = rollout.episode()
                replay.add_episode(episode)
                normalizer.update(
                    episode.observations, episode.achieved_goals, episode.desired_goal
                )
            if step < config.total_steps and finished.any():
                observation = reset_lanes(finished)
            training_seconds += time.perf_counter() - started
            if completed:
                averaged = _mean_metrics(metrics)
                if teacher_log is not None:
                    teacher_log.write({"step": step, **averaged})
                for rollout in completed:
                    info = rollout.info
                    if jsrl_log is not None:
                        jsrl_log.write(
                            {
                                "step": step,
                                "episode": rollout.index,
                                "guide_limit": rollout.guide_limit,
                                "teacher_steps": rollout.guide_steps,
                                "actor_steps": len(rollout.actions) - rollout.guide_steps,
                                "lifted_at_handoff": int(rollout.lifted_by_guide),
                                "success": int(info["is_success"]),
                            }
                        )
                    progress.write(
                        {
                            "step": step,
                            "episode": rollout.index,
                            "replay_size": replay.size,
                            "return": rollout.total_reward,
                            "reward_offset_sum": sum(rollout.offsets),
                            "success": float(info["is_success"]),
                            "final_distance_m": float(
                                np.linalg.norm(rollout.achieved_goals[-1] - rollout.goal)
                            ),
                            "steps_per_second": (step - logged_step) / training_seconds,
                            "demo_fraction": demo_fraction,
                            "critic_updates": agent.critic_updates,
                            "actor_updates": agent.actor_updates,
                            "lifted_with_contact": int(
                                info.get("picked", rollout.longest_lift >= 5)
                            ),
                            "max_cube_height_m": info.get("max_cube_height_m", ""),
                            **averaged,
                        }
                    )
                logged_step, training_seconds, metrics = step, 0.0, []
            save_and_evaluate()
        return checkpoint

    while step < config.total_steps:
        observation, _ = env.reset(seed=config.seed + episode_index)
        observations = [np.asarray(observation["observation"])]
        achieved_goals = [np.asarray(observation["achieved_goal"])]
        desired_goal = np.asarray(observation["desired_goal"], dtype=np.float32)
        actor_observations = [observation["actor"]] if actor_shapes else None
        actions, terminated_flags, reward_offsets = [], [], []
        episode_return = 0.0
        started = time.perf_counter()
        info: dict[str, Any] = {}
        metrics = []
        streak = longest_lift = 0

        for _ in range(min(spec.horizon, config.total_steps - step)):
            action = (
                rng.uniform(-1.0, 1.0, spec.action_dim).astype(np.float32)
                if step < config.random_steps
                else _act(agent, observation, normalizer)
            )
            observation, reward, terminated, truncated, info = env.step(action)
            observations.append(np.asarray(observation["observation"]))
            achieved_goals.append(np.asarray(observation["achieved_goal"]))
            if actor_observations is not None:
                actor_observations.append(observation["actor"])
            actions.append(action)
            terminated_flags.append(terminated)
            reward_offsets.append(float(info.get("reward_offset", 0.0)))
            episode_return += float(reward)
            step += 1
            streak = _lift_streak(info, streak)
            longest_lift = max(longest_lift, streak)
            if is_rlpd and replay.size >= max(config.update_after, config.batch_size):
                metrics.append(update_agent(step))
            if terminated or truncated:
                break

        replay.add_episode(
            GoalEpisode(
                np.asarray(observations, dtype=np.float32),
                np.asarray(achieved_goals, dtype=np.float32),
                desired_goal,
                np.asarray(actions, dtype=np.float32),
                np.asarray(terminated_flags, dtype=np.float32),
                np.asarray(reward_offsets, dtype=np.float32),
                (
                    {
                        name: np.stack([obs[name] for obs in actor_observations])
                        for name in actor_shapes
                    }
                    if actor_observations is not None
                    else None
                ),
            )
        )
        normalizer.update(np.asarray(observations), np.asarray(achieved_goals), desired_goal)

        if not is_rlpd and replay.size >= max(config.update_after, config.batch_size):
            for _ in range(len(actions) * config.updates_per_step):
                metrics.append(update_agent(step))
        averaged = _mean_metrics(metrics)
        if teacher_log is not None:
            teacher_log.write({"step": step, **averaged})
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
                "steps_per_second": len(actions) / elapsed,
                "demo_fraction": demo_fraction,
                "critic_updates": agent.critic_updates if is_rlpd else "",
                "actor_updates": agent.actor_updates if is_rlpd else "",
                "lifted_with_contact": (
                    int(info.get("picked", longest_lift >= 5))
                    if "cube_gripper_contact" in info
                    else ""
                ),
                "max_cube_height_m": info.get("max_cube_height_m", ""),
                **averaged,
            }
        )
        episode_index += 1

        save_and_evaluate()

    return checkpoint
