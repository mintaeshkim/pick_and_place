"""Collect 100 balanced, successful demonstrations with a scripted IK expert."""

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, replace
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from numpy.typing import NDArray

from config import CONTROLLED_PLACEMENT, DEFAULT_SCENE, ControlConfig
from demos.dataset import (
    DemoDataset,
    DemoEpisode,
    DemoError,
    DemoSource,
    PlacementMiss,
    _replay_episode,
    audit_stages,
    checksum,
)
from demos.grasp_quality import MAX_CLOSE_SLIDE_MM, measure_grasp, reject_grasp
from demos.ik import MujocoIK
from demos.ordered import RELEASE_RETREAT_M, OrderedPickPlace
from robot.control import ActionBoundsError, JointAction
from task.env import ARCHIVED_TASK, SO101_TASK, START_SIDES, FrameEnv, frame_side
from task.world import FRAME_OUTER_HALF_M

FRAME_SIDES = ("base", "far", "+y", "-y")


def retreat_rise_mm(episode: DemoEpisode) -> float:
    """Measured TCP rise from the first retreat command to the last stored observation."""
    phases = episode.metadata["phase_steps"]
    if not phases.get("retreat"):
        return 0.0
    start = len(episode.actions) - phases["retreat"] - phases.get("hold", 0)
    return 1000 * (float(episode.observations[-1, 2]) - float(episode.observations[start, 2]))


def collect(output: Path, *, exclude_far=False, horizontal_grasp=False) -> None:
    """Collect on the nominal SysID arm; publish only after an independent action replay."""
    if output.name != "demos.npz" or (output.parent.exists() and any(output.parent.iterdir())):
        raise DemoError(f"Will not overwrite {output.parent}. Use a new, empty --data-dir.")
    data = Path(__file__).resolve().parents[1] / "data"
    reference = data / "ordered-demos/demos.npz"
    if not reference.exists():
        reference = data / "sysid-40ms/demos.npz"
    fixed = not exclude_far
    horizontal_grasp = horizontal_grasp or fixed
    if horizontal_grasp:
        reference = data / "three-side-controlled-demos/demos.npz"
    # Reuse only the reset seeds, never a recorded command, label or trajectory.
    seeds = (
        [ep.metadata["seed"] for ep in DemoDataset.load(reference).episodes]
        if not fixed and horizontal_grasp and reference.exists()
        else []
    )
    task = replace(
        SO101_TASK if fixed else ARCHIVED_TASK,
        exclude_far_starts=exclude_far,
        home_wrist_roll_deg=-90 if horizontal_grasp else 0,
        placement_rule=CONTROLLED_PLACEMENT if horizontal_grasp else ARCHIVED_TASK.placement_rule,
    )
    physics = {"dynamics_dr": fixed, "actuator_dr": fixed}
    with (
        FrameEnv(task=task, demo_stages=horizontal_grasp, **physics) as env,
        FrameEnv(task=replace(task, placement_rule=CONTROLLED_PLACEMENT), **physics) as grader,
    ):
        episodes, failed = collect_balanced(
            env,
            ScriptedDemonstrator(env),
            preferred=seeds,
            seed_start=60_000 if exclude_far else 50_000,
            grader=grader,
            horizontal_grasp=horizontal_grasp,
        )

    output.parent.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent.parent) as temp:
        staged = Path(temp) / "verified"
        path = staged / output.name
        DemoDataset(tuple(episodes)).save(path)
        source = DemoSource.load(path, for_training=True)
        replayed, report = audit_stages(source, placement_rule=task.placement_rule)
        if not all(n == 100 for n in report["counts"].values()):
            raise ValueError(f"Independent replay failed: {report['counts']}")
        selected = {ep.metadata["seed"] for ep in episodes}
        bins = Counter(
            (ep.metadata["collection_side"], ep.metadata["collection_bin"]) for ep in episodes
        )
        if len(selected) != 100 or bins != coverage_targets(100, exclude_far, fixed_frame=fixed):
            raise ValueError("Expected 100 different resets with the requested coverage")
        for saved, replay, trial in zip(episodes, replayed, report["trials"], strict=True):
            if not all(
                np.array_equal(getattr(saved, k), getattr(replay, k))
                for k in ("actions", "observations", "achieved_goals", "rewards", "terminated")
            ):
                raise ValueError(f"Replay differs from the recorded trajectory: {trial['seed']}")
            start, end = saved.metadata["close_at"], saved.metadata["close_end"]
            during_close = replay.observations[start - 1 : end + 1]
            arm_commands = during_close[:, 25:30]
            if not (
                0
                < trial["aligned_at"]
                < start
                <= trial["grasped_at"]
                <= end
                < trial["lifted_at"]
                <= trial["carried_at"]
                < trial["placed_at"]
                and np.all(arm_commands == arm_commands[0])
                and np.all(replay.actions[: start - 1, 5] > 0)
                and np.all(replay.actions[start - 1 : end, 5] < 0)
            ):
                raise ValueError(f"Close did not hold the aligned arm pose: {trial['seed']}")
            drift = 1000 * np.linalg.norm(during_close[:, :2] - during_close[0, :2], axis=1)
            trial.update(close_at=start, close_end=end, max_close_tcp_xy_mm=float(drift.max()))
            trial.update(saved.metadata["grasp_quality"])
            if horizontal_grasp:
                rise = retreat_rise_mm(replay)
                if rise <= 0:
                    raise ValueError(f"No measured upward retreat in replay: {trial['seed']}")
                trial["retreat_rise_mm"] = rise
        report.update(
            robot_xml=source.dataset.task_config.robot_xml,
            robot_xml_sha256=episodes[0].metadata["robot_xml_sha256"],
            verified_placements=len(replayed),
            quality_limit_close_peak_xy_mm=MAX_CLOSE_SLIDE_MM,
            transitions=sum(len(ep.actions) for ep in episodes),
            saved_by_side=dict(Counter(ep.metadata["collection_side"] for ep in episodes)),
            attempted_rollouts=len(episodes) + sum(failed.values()),
            failed_attempts=dict(failed),
            reference_seed_overlap=len(set(seeds) & selected),
            reference_sha256=checksum(reference) if seeds else None,
        )
        if horizontal_grasp:
            if any(
                ep.metadata["demo_ik"]["roll_offset_deg"] != -90
                or ep.metadata["home_wrist_roll_deg"] != -90
                for ep in episodes
            ):
                raise ValueError("Expected camera-up home and horizontal grasp in every demo")
            report.update(
                home_wrist_roll_deg=-90,
                grasp_roll_minus_pan_deg=-90,
                release_retreat_m=RELEASE_RETREAT_M,
            )
        # Reload and replay the archived actions in a fresh instance of the actual RL goal.
        with FrameEnv(task=replace(task, placement_rule=CONTROLLED_PLACEMENT), **physics) as grader:
            rows = []
            for ep in source.dataset.episodes:
                verified = _replay_episode(grader, ep)
                m = verified.metadata
                rows.append(
                    {
                        "seed": m["seed"],
                        "side": m["collection_side"],
                        "reason": "pass",
                        "last_action_step": len(verified.actions),
                        "lift_step": m["lift_tick"] // grader.world.substeps,
                        "release_tick": m["release_tick"],
                        "landing_tick": m["landing_tick"],
                        "confirm_tick": m["confirm_tick"],
                        "release_height_mm": 1000 * m["release_height_m"],
                        "xy_landing_mm": 1000 * m["landing_xy_distance_m"],
                    }
                )
        audit = {
            "dataset_sha256": source.sha256,
            "placement_rule": CONTROLLED_PLACEMENT,
            "new_passed": len(rows),
            "saved_by_side": report["saved_by_side"],
            "episodes": rows,
        }
        (staged / "placement-audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        path.with_suffix(".collection.json").write_text(json.dumps(report, indent=2) + "\n")
        staged.rename(output.parent)
    print(f"Verified {len(episodes)}/100 ordered placements: {output}", flush=True)


def coverage_targets(episodes, exclude_far=False, *, fixed_frame=False):
    if fixed_frame:
        n, extra = divmod(episodes, len(START_SIDES))
        return {(side, 0): n + (i < extra) for i, side in enumerate(START_SIDES)}
    if exclude_far:
        # Ten equally weighted bins: two near the base, four on each lateral side.
        bins = [(s, i) for s, n in (("base", 2), ("+y", 4), ("-y", 4)) for i in range(n)]
        count, extra = divmod(episodes, len(bins))
        return {key: count + (i < extra) for i, key in enumerate(bins)}
    per_side, remainder = divmod(episodes, len(FRAME_SIDES))
    targets = {}
    for i, side in enumerate(FRAME_SIDES):
        bins = 2 if side in ("base", "far") else 4
        per_bin, rest = divmod(per_side + int(i < remainder), bins)
        for index in range(bins):
            targets[side, index] = per_bin + int(index < rest)
    return targets


def coverage_bin(task, cube_xy, frame_xy, clearance):
    side = frame_side(cube_xy, frame_xy)
    if task.fixed_frame:
        return side, 0
    dy = cube_xy[1] - frame_xy[1]
    if side in ("base", "far"):
        return side, int(dy >= 0)
    x_mid = (task.cube_xy_low_m[0] + task.cube_xy_high_m[0]) / 2
    half_y = task.cube_xy_high_m[1] if dy > 0 else -task.cube_xy_low_m[1]
    frame_y = task.goal_xyz_low_m[1] if dy > 0 else task.goal_xyz_high_m[1]
    # Split the lateral band between its exclusion boundary and furthest possible reset.
    outer = abs(dy) >= (clearance + half_y + abs(frame_y)) / 2
    return side, 2 * int(cube_xy[0] >= x_mid) + int(outer)


def collect_balanced(
    env,
    demonstrator,
    count=100,
    seed_start=50_000,
    max_attempts=20_000,
    preferred=(),
    grader=None,
    *,
    horizontal_grasp=False,
    targets=None,
    table_height_mm=None,
):
    targets = (
        coverage_targets(count, env.task.exclude_far_starts, fixed_frame=env.task.fixed_frame)
        if targets is None
        else targets
    )
    if sum(targets.values()) != count:
        raise ValueError("coverage quotas must sum to the requested count")
    height = {} if table_height_mm is None else {"table_height_mm": table_height_mm}
    episodes = []
    accepted, failed = Counter(), Counter()
    previous = set(preferred)
    seeds = chain(
        dict.fromkeys(preferred),
        (s for s in range(seed_start, seed_start + max_attempts) if s not in previous),
    )
    for seed in seeds:
        _, info = env.reset(seed=seed, options=height or None)
        clearance = FRAME_OUTER_HALF_M + env.world.model.geom_size[env.world.cube_geom, 0]
        cube, frame = info["cube_position_true_m"], info["goal_xyz_m"]
        region = coverage_bin(env.task, cube[:2], frame[:2], clearance)
        if accepted[region] >= targets[region]:
            continue
        side, index = region
        # Close parallel to the nearest rim instead of swinging the moving jaw across it.
        first = (83, 90) if side in ("base", "far") else (90, 0)
        poses = [
            first,
            (90, 0),
            (80, 0),
            (90, 90),
            (83, -90),
            (90, -90),
            (83, 90),
            (85, 0),
            (80, 90),
            (80, -90),
        ]
        if horizontal_grasp:
            # Change pitch if the grasp or the landing fails, never flip camera/jaw direction.
            poses = [(p, -90) for p in (83, 90, 80, 85)]
        for pitch, roll in dict.fromkeys(poses):
            episode = demonstrator.collect(seed, pitch=pitch, roll=roll, **height)
            if episode is not None:
                # Demo quality only: a late command can time out before the arm rises.
                if horizontal_grasp and retreat_rise_mm(episode) <= 0:
                    failed["no_measured_upward_retreat"] += 1
                    continue
                metrics = measure_grasp(env, episode)
                reason = reject_grasp(metrics)
                if reason:
                    failed[reason] += 1
                    continue
                if grader is not None:
                    try:
                        _replay_episode(grader, episode)
                    except PlacementMiss:
                        failed["controlled_placement"] += 1
                        continue
                episode.metadata["grasp_quality"] = metrics
                break
            failed[demonstrator.failure_reason] += 1
        else:
            continue
        episode.metadata.update(
            scene=DEFAULT_SCENE,
            collection_side=side,
            collection_bin=index,
            collection_method=f"jaw_clearance_ik:pitch={pitch},roll={roll}",
        )
        if env.task.exclude_far_starts:
            episode.metadata["exclude_far_starts"] = True
        accepted[region] += 1
        episodes.append(episode)
        if len(episodes) % 10 == 0 or len(episodes) == count:
            print(
                f"collected {len(episodes)}/{count} seed={seed} "
                f"side={side} steps={len(episode.actions)}",
                flush=True,
            )
        if len(episodes) == count:
            break
    if len(episodes) != count:
        missing = {
            key: target - accepted[key] for key, target in targets.items() if target > accepted[key]
        }
        raise RuntimeError(f"collected {len(episodes)}/{count}; remaining bins {missing}")
    return episodes, failed


class ScriptedDemonstrator:
    """Use smooth IK only to collect demos; the learning environment executes joint deltas."""

    def __init__(
        self,
        env: FrameEnv,
        *,
        ik_control: ControlConfig | None = None,
        transport_control: ControlConfig | None = None,
        descend_tolerance_m: float = 0.003,
        transit_height_m: float | None = None,
    ):
        self.env = env
        self.robot_xml_sha256 = checksum(env.world.robot_xml_path)
        self.grasp_ik = MujocoIK(env.world.model, ik_control or env.control_config)
        self.transport_ik = (
            MujocoIK(env.world.model, transport_control) if transport_control is not None else None
        )
        self.ik = self.grasp_ik
        self.descend_tolerance_m = descend_tolerance_m
        self.transit_height_m = transit_height_m
        self.max_cartesian_delta_m = (
            np.asarray(env.control_config.max_cartesian_velocity_m_s) / env.task.fps
        )
        self.observations: list[NDArray] = []
        self.achieved_goals: list[NDArray] = []
        self.actions: list[NDArray] = []
        self.rewards: list[float] = []
        self.terminated: list[float] = []
        self.phase_steps: dict[str, int] = {}
        self.failure_reason = ""
        self.last_observation: dict[str, NDArray] | None = None
        self.last_info: dict[str, Any] = {}
        self.ordered = OrderedPickPlace(env, self._step)

    def _record_initial(self, observation: dict[str, NDArray]) -> None:
        self.observations = [observation["observation"].copy()]
        self.achieved_goals = [observation["achieved_goal"].copy()]
        self.actions, self.rewards, self.terminated = [], [], []
        self.phase_steps = {}
        self.failure_reason = ""
        self.done = False
        self.last_observation = observation
        self.ik = self.grasp_ik
        self.ik.reset()

    def _action(self, target: NDArray, gripper: float) -> NDArray:
        if self.last_observation is None:
            raise RuntimeError("demonstrator must be reset")
        gripper_xyz = self.last_observation["observation"][:3]
        delta = np.clip(
            np.asarray(target) - gripper_xyz,
            -self.max_cartesian_delta_m,
            self.max_cartesian_delta_m,
        )
        control = self.env.control_config
        opening = control.gripper_min + 0.5 * (gripper + 1.0) * (
            control.gripper_max - control.gripper_min
        )
        measured = self.env.world.joint_state().astype(np.float64)
        joint = self.ik.solve(measured[:5], float(measured[5]), delta, opening)
        target = measured[:5] + joint.delta_q_deg
        request = JointAction(target - self.env.joint_controller.target_deg, opening)
        return self.env.codec.encode_action(request)

    def _step(self, action: NDArray, phase: str) -> bool:
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.ik.commit(info["joint_target_deg"])
        self.actions.append(action.copy())
        self.rewards.append(float(reward))
        self.terminated.append(float(terminated))
        self.observations.append(observation["observation"].copy())
        self.achieved_goals.append(observation["achieved_goal"].copy())
        self.phase_steps[phase] = self.phase_steps.get(phase, 0) + 1
        self.last_observation, self.last_info = observation, info
        self.done = terminated or truncated
        return self.done

    def _move(
        self,
        phase: str,
        target: NDArray | Callable[[], NDArray],
        gripper: float,
        maximum_steps: int,
        tolerance_m: float = 0.003,
        stable_steps: int = 2,
        reached: Callable[[], bool] | None = None,
    ) -> bool:
        stable = 0
        for _ in range(maximum_steps):
            if self.done:
                return bool(self.terminated[-1])
            waypoint = target() if callable(target) else target
            self._step(self._action(waypoint, gripper), phase)
            within_tolerance = (
                reached()
                if reached is not None
                else np.linalg.norm(self.last_observation["observation"][:3] - waypoint)
                <= tolerance_m
            )
            stable = stable + 1 if within_tolerance else 0
            if stable >= stable_steps:
                return True
        return False

    def _dwell(self, phase: str, target: NDArray, gripper: float, steps: int) -> bool:
        for _ in range(steps):
            if self.done:
                return bool(self.terminated[-1])
            self._step(self._action(target, gripper), phase)
        return True

    def _fail(self, reason: str) -> None:
        self.failure_reason = reason

    def collect(
        self, seed: int, *, pitch: float = 90, roll: float = 0, table_height_mm: int | None = None
    ) -> DemoEpisode | None:
        try:
            return self._collect(seed, pitch, roll, table_height_mm)
        except ActionBoundsError:
            self._fail("action_bounds")
            return None

    def _collect(self, seed, pitch, roll, table_height_mm) -> DemoEpisode | None:
        options = {"table_height_mm": table_height_mm} if table_height_mm is not None else None
        observation, reset_info = self.env.reset(seed=seed, options=options)
        self._record_initial(observation)
        if self.env.progress is not None:
            reason = self.ordered.run(pitch, roll)
            if reason or not self.last_info["is_success"]:
                self._fail(reason or self.last_info.get("placement_failure") or "placement_timeout")
                return None
            return self._episode(
                seed,
                reset_info,
                {
                    "demonstrator": "fixed_jaw_clearance_ik",
                    "demo_ik": {
                        "grasp_pitch_deg": pitch,
                        "roll_offset_deg": roll,
                    },
                    "close_at": self.ordered.close_at,
                    "close_end": self.ordered.close_end,
                    **(
                        {"release_retreat_m": RELEASE_RETREAT_M}
                        if self.env.controlled is not None
                        else {}
                    ),
                },
            )
        # The original scripted path is kept for reproducing legacy lift-and-place experiments.
        cube_start = observation["achieved_goal"].astype(np.float64)
        goal = observation["desired_goal"].astype(np.float64)

        pregrasp = cube_start + [0.0, 0.0, 0.06]
        grasp = cube_start + [0.0, 0.0, 0.005]
        if not self._move("pregrasp", pregrasp, 1.0, 55, tolerance_m=0.005, stable_steps=1):
            self._fail("pregrasp")
            return None
        if not self._move(
            "descend", grasp, 1.0, 40, tolerance_m=self.descend_tolerance_m, stable_steps=1
        ):
            self._fail("descend")
            return None
        grasp_position = self.last_observation["observation"][:3].copy()
        if not self._dwell("close", grasp_position, -1.0, 20):
            self._fail("close_horizon")
            return None
        if not self.last_info["cube_gripper_contact"]:
            self._fail("grasp_contact")
            return None

        lift = grasp_position + [0.0, 0.0, 0.08]
        self._move("lift", lift, -1.0, 40, tolerance_m=0.005, stable_steps=1)
        if self.last_info["max_cube_height_m"] < 0.06:
            self._fail("lift_height")
            return None

        cube = self.last_observation["achieved_goal"].astype(np.float64)
        transit_height = max(0.10, float(cube[2]), float(goal[2]))
        if self.transit_height_m is not None:
            transit_height = max(self.transit_height_m, float(goal[2]))
        transit_cube = np.array([goal[0], goal[1], transit_height])
        if self.transport_ik is not None:
            self.transport_ik.previous_command_deg = self.ik.previous_command_deg.copy()
            self.transport_ik.previous_velocity_deg_s[:] = self.ik.previous_velocity_deg_s
            self.ik = self.transport_ik

        def transit_gripper() -> NDArray:
            cube_error = transit_cube - self.last_observation["achieved_goal"]
            return self.last_observation["observation"][:3] + cube_error

        if not self._move(
            "transport",
            transit_gripper,
            -1.0,
            65,
            tolerance_m=0.006,
            stable_steps=1,
            reached=lambda: bool(
                np.linalg.norm(self.last_observation["achieved_goal"] - transit_cube) <= 0.015
            ),
        ):
            self._fail("transport")
            return None

        def goal_gripper() -> NDArray:
            cube_error = goal - self.last_observation["achieved_goal"]
            return self.last_observation["observation"][:3] + cube_error

        if not self._move(
            "place",
            goal_gripper,
            -1.0,
            45,
            stable_steps=1,
            reached=lambda: bool(
                np.linalg.norm(self.last_observation["achieved_goal"] - goal) <= 0.008
            ),
        ):
            self._fail("place")
            return None

        release_position = self.last_observation["observation"][:3].copy()
        if not self._dwell("release", release_position, 1.0, 16):
            self._fail("release_horizon")
            return None
        retreat = release_position + [0.0, 0.0, 0.05]
        self._move("retreat", retreat, 1.0, 18, tolerance_m=0.007, stable_steps=1)

        while not self.done:
            position = self.last_observation["observation"][:3]
            self._step(self._action(position, 1.0), "hold")

        if not self.terminated[-1]:
            self._fail("final_validation")
            return None

        return self._episode(
            seed,
            reset_info,
            {
                "demonstrator": "acceleration_continuous_ik",
                "demo_ik": {
                    "grasp_pitch_deg": self.grasp_ik.config.preferred_gripper_pitch_deg,
                    "transport_pitch_deg": self.ik.config.preferred_gripper_pitch_deg,
                    "descend_tolerance_m": self.descend_tolerance_m,
                    "transit_height_m": self.transit_height_m,
                },
            },
        )

    def _episode(self, seed, reset_info, expert):
        goal = self.last_observation["desired_goal"]
        final_error = float(np.linalg.norm(self.last_observation["achieved_goal"] - goal))
        episode = DemoEpisode(
            np.asarray(self.observations, dtype=np.float32),
            np.asarray(self.achieved_goals, dtype=np.float32),
            goal.astype(np.float32),
            np.asarray(self.actions, dtype=np.float32),
            np.asarray(self.rewards, dtype=np.float32),
            np.asarray(self.terminated, dtype=np.float32),
            {
                "source": "sim",
                **({"fixed_frame": True} if self.env.task.fixed_frame else {}),
                **(
                    {"demo_physics_dr": True}
                    if self.env.dynamics is not None and self.env.actuation is not None
                    else {}
                ),
                "robot_xml": self.env.task.robot_xml,
                "placement_rule": self.env.task.placement_rule,
                "robot_xml_sha256": self.robot_xml_sha256,
                "goal_type": self.env.task.goal_type,
                "action_mode": self.env.control_config.joint_action_mode,
                "control_config": asdict(self.env.control_config),
                "actuator": "mujoco_position",
                "actuator_kp": self.env.world.model.actuator_gainprm[
                    self.env.world.actuators, 0
                ].tolist(),
                "actuator_kv": (
                    -self.env.world.model.actuator_biasprm[self.env.world.actuators, 2]
                ).tolist(),
                **expert,
                **(
                    {"home_wrist_roll_deg": self.env.task.home_wrist_roll_deg}
                    if self.env.task.home_wrist_roll_deg
                    else {}
                ),
                "control_fps": self.env.task.fps,
                "command_history_steps": len(self.env.encoder.command_history),
                "max_joint_delta_rad": list(self.env.control_config.max_joint_delta_rad),
                "seed": seed,
                **(
                    {
                        "table_heights_mm": list(self.env.task.table_heights_mm),
                        "table_height_mm": reset_info["table_height_mm"],
                    }
                    if len(self.env.task.table_heights_mm) > 1
                    else {}
                ),
                "initial_yaw_range_deg": self.env.task.initial_yaw_range_deg,
                "reset_cube_yaw_deg": reset_info["cube_yaw_deg"],
                "reset_frame_yaw_deg": reset_info["frame_yaw_deg"],
                "success": True,
                "table_goal": True,
                "final_error_m": final_error,
                "max_cube_height_m": float(self.last_info["max_cube_height_m"]),
                "phase_steps": self.phase_steps,
                "reset_cube_xyz_m": np.asarray(
                    reset_info["cube_position_true_m"], dtype=float
                ).tolist(),
                "goal_xyz_m": goal.tolist(),
            },
        )
        episode.validate()
        return episode
