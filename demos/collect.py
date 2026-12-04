"""Collect 100 balanced, successful demonstrations with a scripted IK expert."""

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from config import DEFAULT_SCENE, ControlConfig
from demos.dataset import DemoDataset, DemoEpisode
from demos.ik import MujocoIK
from robot.control import ActionBoundsError, JointAction
from task.env import FrameEnv
from task.world import FRAME_OUTER_HALF_M

FRAME_SIDES = ("base", "far", "+y", "-y")


def collect(output: Path) -> None:
    report_path = output.with_suffix(".collection.json")
    if output.exists() or report_path.exists():
        raise FileExistsError("demo collection requires new output paths")
    with FrameEnv() as env:
        episodes, summary, report = collect_balanced(env, ScriptedDemonstrator(env))
    DemoDataset(tuple(episodes)).save(output)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def coverage_targets(episodes):
    per_side, remainder = divmod(episodes, len(FRAME_SIDES))
    targets = {}
    for i, side in enumerate(FRAME_SIDES):
        bins = 2 if side in ("base", "far") else 4
        per_bin, rest = divmod(per_side + int(i < remainder), bins)
        for index in range(bins):
            targets[side, index] = per_bin + int(index < rest)
    return targets


def coverage_bin(task, cube_xy, frame_xy, clearance):
    dx, dy = cube_xy - frame_xy
    if abs(dy) <= FRAME_OUTER_HALF_M:
        return ("base" if dx < 0 else "far"), int(dy >= 0)
    x_mid = (task.cube_xy_low_m[0] + task.cube_xy_high_m[0]) / 2
    half_y = task.cube_xy_high_m[1] if dy > 0 else -task.cube_xy_low_m[1]
    frame_y = task.goal_xyz_low_m[1] if dy > 0 else task.goal_xyz_high_m[1]
    # Split the lateral band between its exclusion boundary and furthest possible reset.
    outer = abs(dy) >= (clearance + half_y + abs(frame_y)) / 2
    return ("+y" if dy > 0 else "-y"), 2 * int(cube_xy[0] >= x_mid) + int(outer)


def collect_balanced(env, demonstrator, count=100, seed_start=50_000, max_attempts=20_000):
    targets = coverage_targets(count)
    clearance = FRAME_OUTER_HALF_M + env.world.model.geom_size[env.world.cube_geom, 1]
    retries = {
        "base": (
            "base_pitch_80",
            ScriptedDemonstrator(
                env, ik_control=replace(env.control_config, preferred_gripper_pitch_deg=80.0)
            ),
        ),
        "far": (
            "far_reach",
            # Reach over the far wall, then return to the nominal pitch for placement.
            ScriptedDemonstrator(
                env,
                ik_control=replace(env.control_config, preferred_gripper_pitch_deg=100.0),
                transport_control=env.control_config,
                descend_tolerance_m=0.005,
                transit_height_m=0.076,
            ),
        ),
    }
    episodes, rows = [], []
    accepted = Counter()
    seen = set()
    for seed in range(seed_start, seed_start + max_attempts):
        seen.add(seed)
        _, info = env.reset(seed=seed)
        cube, frame = info["cube_position_true_m"], info["goal_xyz_m"]
        region = coverage_bin(env.task, cube[:2], frame[:2], clearance)
        if accepted[region] >= targets[region]:
            continue
        side, index = region
        episode = demonstrator.collect(seed)
        default_failure = demonstrator.failure_reason if episode is None else ""
        method, retry_failure = "default", ""
        if episode is None and side in retries:
            method, retry = retries[side]
            episode = retry.collect(seed)
            retry_failure = retry.failure_reason if episode is None else ""
        rows.append(
            {
                "seed": seed,
                "cube_xyz_m": cube.tolist(),
                "frame_xyz_m": frame.tolist(),
                "cube_yaw_deg": info["cube_yaw_deg"],
                "frame_yaw_deg": info["frame_yaw_deg"],
                "side": side,
                "bin": index,
                "saved": episode is not None,
                "method": method,
                "default_failure": default_failure,
                "retry_failure": retry_failure,
            }
        )
        if episode is None:
            continue
        episode.metadata.update(
            scene=DEFAULT_SCENE,
            collection_side=side,
            collection_bin=index,
            collection_method=method,
        )
        accepted[region] += 1
        episodes.append(episode)
        if len(episodes) % 10 == 0 or len(episodes) == count:
            print(
                f"collected {len(episodes)}/{count} seed={seed} "
                f"steps={len(episode.actions)} method={method}",
                flush=True,
            )
        if len(episodes) == count:
            break
    if len(episodes) != count:
        missing = {
            key: target - accepted[key] for key, target in targets.items() if target > accepted[key]
        }
        raise RuntimeError(f"collected {len(episodes)}/{count}; remaining bins {missing}")
    summary = {
        "scene": DEFAULT_SCENE,
        "episodes": len(episodes),
        "table_goals": len(episodes),
        "air_goals": 0,
        "mean_episode_steps": sum(len(ep.actions) for ep in episodes) / len(episodes),
        "mean_final_error_m": sum(ep.metadata["final_error_m"] for ep in episodes) / len(episodes),
        "failed_attempts": dict(
            Counter(
                row["retry_failure"] or row["default_failure"] for row in rows if not row["saved"]
            )
        ),
        "saved_by_side": {
            side: sum(accepted[key] for key in targets if key[0] == side) for side in FRAME_SIDES
        },
        "saved_by_method": dict(Counter(row["method"] for row in rows if row["saved"])),
    }
    return (
        episodes,
        summary,
        {
            **summary,
            "first_seed": seed_start,
            "last_seed_seen": seed,
            "candidates_seen": len(seen),
            "attempts": rows,
            "bins": [
                {"side": side, "bin": index, "target": target, "saved": accepted[side, index]}
                for (side, index), target in targets.items()
            ],
        },
    )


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

    def _step(self, action: NDArray, phase: str) -> None:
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

    def collect(self, seed: int) -> DemoEpisode | None:
        try:
            return self._collect(seed)
        except ActionBoundsError:
            self._fail("action_bounds")
            return None

    def _collect(self, seed: int) -> DemoEpisode | None:
        observation, reset_info = self.env.reset(seed=seed)
        self._record_initial(observation)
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

        final_error = float(np.linalg.norm(self.last_observation["achieved_goal"] - goal))
        if not self.terminated[-1]:
            self._fail("final_validation")
            return None

        episode = DemoEpisode(
            np.asarray(self.observations, dtype=np.float32),
            np.asarray(self.achieved_goals, dtype=np.float32),
            goal.astype(np.float32),
            np.asarray(self.actions, dtype=np.float32),
            np.asarray(self.rewards, dtype=np.float32),
            np.asarray(self.terminated, dtype=np.float32),
            {
                "source": "sim",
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
                "demonstrator": "acceleration_continuous_ik",
                "demo_ik": {
                    "grasp_pitch_deg": self.grasp_ik.config.preferred_gripper_pitch_deg,
                    "transport_pitch_deg": self.ik.config.preferred_gripper_pitch_deg,
                    "descend_tolerance_m": self.descend_tolerance_m,
                    "transit_height_m": self.transit_height_m,
                },
                "control_fps": self.env.task.fps,
                "command_history_steps": len(self.env.encoder.command_history),
                "max_joint_delta_rad": list(self.env.control_config.max_joint_delta_rad),
                "seed": seed,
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
