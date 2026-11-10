"""Shared simulation/real demonstration format and scripted MuJoCo collector."""

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from agent.goal import GoalSpec
from agent.replay import GoalEpisode
from so101.config import ControlConfig
from so101.contracts import CartesianAction, JointAction
from so101.control import direct_joint_target
from so101.goal_env import BASE_OBSERVATION_DIM, SO101_CONTROL, SO101_GOAL_SPEC, SO101GoalEnv
from so101.kinematics import MujocoIK
from so101.normalization import ActionBoundsError, JointPolicyCodec

DEMO_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class DemoEpisode:
    observations: NDArray
    achieved_goals: NDArray
    desired_goal: NDArray
    actions: NDArray
    rewards: NDArray
    terminated: NDArray
    metadata: dict[str, Any]

    def validate(self, spec: GoalSpec | None = None) -> None:
        # Old datasets remain readable; training still checks its exact observation/action spec.
        if spec is None:
            spec = replace(
                SO101_GOAL_SPEC,
                observation_dim=self.observations.shape[-1],
                action_dim=self.actions.shape[-1],
            )
        if spec.action_dim not in (4, 6):
            raise ValueError("demo action must be Cartesian (4D) or joint (6D)")
        expected = {
            "observations": (spec.horizon + 1, spec.observation_dim),
            "achieved_goals": (spec.horizon + 1, spec.goal_dim),
            "desired_goal": (spec.goal_dim,),
            "actions": (spec.horizon, spec.action_dim),
            "rewards": (spec.horizon,),
            "terminated": (spec.horizon,),
        }
        for name, shape in expected.items():
            value = np.asarray(getattr(self, name))
            if value.shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must contain finite values")
        if np.max(np.abs(self.actions)) > 1.0 + 1e-5:
            raise ValueError("demo actions must be normalized to [-1, 1]")
        if self.metadata.get("source") not in ("sim", "real"):
            raise ValueError("demo metadata source must be sim or real")

    def goal_episode(self) -> GoalEpisode:
        self.validate()
        return GoalEpisode(
            np.asarray(self.observations, dtype=np.float32),
            np.asarray(self.achieved_goals, dtype=np.float32),
            np.asarray(self.desired_goal, dtype=np.float32),
            np.asarray(self.actions, dtype=np.float32),
            np.asarray(self.terminated, dtype=np.float32),
        )


@dataclass(frozen=True, slots=True)
class DemoDataset:
    episodes: tuple[DemoEpisode, ...]

    def __post_init__(self) -> None:
        if not self.episodes:
            raise ValueError("demo dataset cannot be empty")
        for episode in self.episodes:
            episode.validate()
        if len({episode.actions.shape[-1] for episode in self.episodes}) != 1:
            raise ValueError("cannot mix Cartesian and joint demonstrations")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            schema_version=np.array(DEMO_SCHEMA_VERSION, dtype=np.int64),
            observations=np.stack([episode.observations for episode in self.episodes]),
            achieved_goals=np.stack([episode.achieved_goals for episode in self.episodes]),
            desired_goals=np.stack([episode.desired_goal for episode in self.episodes]),
            actions=np.stack([episode.actions for episode in self.episodes]),
            rewards=np.stack([episode.rewards for episode in self.episodes]),
            terminated=np.stack([episode.terminated for episode in self.episodes]),
            metadata_json=np.array(
                json.dumps([episode.metadata for episode in self.episodes], sort_keys=True)
            ),
        )

    @classmethod
    def load(cls, path: str | Path) -> "DemoDataset":
        with np.load(path, allow_pickle=False) as payload:
            if int(payload["schema_version"]) != DEMO_SCHEMA_VERSION:
                raise ValueError("unsupported demo dataset schema")
            metadata = json.loads(str(payload["metadata_json"]))
            arrays = {name: payload[name] for name in payload.files if name != "metadata_json"}
        count = len(arrays["observations"])
        if len(metadata) != count:
            raise ValueError("demo metadata count does not match episode arrays")
        episodes = tuple(
            DemoEpisode(
                arrays["observations"][index],
                arrays["achieved_goals"][index],
                arrays["desired_goals"][index],
                arrays["actions"][index],
                arrays["rewards"][index],
                arrays["terminated"][index],
                metadata[index],
            )
            for index in range(count)
        )
        return cls(episodes)

    @property
    def goal_episodes(self) -> tuple[GoalEpisode, ...]:
        return tuple(episode.goal_episode() for episode in self.episodes)


def add_command_history(
    episode: DemoEpisode, control: ControlConfig = SO101_CONTROL
) -> DemoEpisode:
    """Recover the two previously issued targets from a joint-action recording, without rollout."""
    episode.validate(replace(SO101_GOAL_SPEC, observation_dim=BASE_OBSERVATION_DIM))
    if episode.metadata.get("action_mode") != "joint_delta_measured+absolute_gripper":
        raise ValueError("command reconstruction requires measured-relative joint actions")
    if episode.metadata.get("control_fps") != control.fps or not np.allclose(
        episode.metadata.get("max_joint_delta_rad", []), control.max_joint_delta_rad
    ):
        raise ValueError("demo command settings do not match the requested control config")
    codec = JointPolicyCodec(control)
    initial = episode.observations[0, [9, 10, 11, 12, 13, 19]]
    commands = [initial, initial]
    for state, action in zip(episode.observations[:-1], episode.actions, strict=True):
        target = direct_joint_target(state[9:14], codec.decode_action(action), control)
        commands.append(np.r_[target.joint_target_deg, target.gripper_target])
    commands = np.asarray(commands, dtype=np.float32)
    observations = np.concatenate((episode.observations, commands[1:], commands[:-1]), axis=1)
    return replace(
        episode,
        observations=observations,
        metadata={**episode.metadata, "command_history_steps": 2},
    )


class ScriptedDemonstrator:
    """Use smooth IK only to collect demos; the learning environment executes joint deltas."""

    def __init__(self, env: SO101GoalEnv, final_tolerance_m: float = 0.01):
        self.env = env
        if env.base.action_mode != "joint":
            raise ValueError("collect demonstrations in the joint-action environment")
        self.ik = MujocoIK(env.base.world.model, env.control_config)
        self.final_tolerance_m = final_tolerance_m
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
        self.last_observation = observation
        self.ik.reset()

    def _joint_action(self, action: CartesianAction) -> NDArray:
        measured = self.env.base.world.joint_state().astype(np.float64)
        joint = self.ik.solve(
            measured[:5], float(measured[5]), action.delta_position_m, action.gripper_target
        )
        target = measured[:5] + joint.delta_q_deg
        controller = self.env.base.joint_controller
        if controller is None:
            self.ik.commit(target)
        else:
            joint = JointAction(target - controller.target_deg, joint.gripper_target)
        return self.env.codec.encode_action(joint)

    def _action(self, target: NDArray, gripper: float) -> NDArray:
        if self.last_observation is None:
            raise RuntimeError("demonstrator must be reset")
        gripper_xyz = self.last_observation["observation"][:3]
        delta = np.clip(
            np.asarray(target) - gripper_xyz,
            -self.env.max_cartesian_delta_m,
            self.env.max_cartesian_delta_m,
        )
        control = self.env.control_config
        opening = control.gripper_min + 0.5 * (gripper + 1.0) * (
            control.gripper_max - control.gripper_min
        )
        return self._joint_action(CartesianAction(delta, opening))

    def _step(self, action: NDArray, phase: str) -> None:
        observation, reward, terminated, _, info = self.env.step(action)
        if self.env.base.joint_controller is not None:
            self.ik.commit(info["joint_target_deg"])
        self.actions.append(action.copy())
        self.rewards.append(float(reward))
        self.terminated.append(float(terminated))
        self.observations.append(observation["observation"].copy())
        self.achieved_goals.append(observation["achieved_goal"].copy())
        self.phase_steps[phase] = self.phase_steps.get(phase, 0) + 1
        self.last_observation, self.last_info = observation, info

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
            if len(self.actions) >= self.env.goal_spec.horizon:
                return False
        return False

    def _dwell(self, phase: str, target: NDArray, gripper: float, steps: int) -> bool:
        for _ in range(steps):
            if len(self.actions) >= self.env.goal_spec.horizon:
                return False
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
        table_goal = bool(goal[2] <= self.env.task.table_goal_height_m + 1e-6)

        pregrasp = cube_start + [0.0, 0.0, 0.06]
        grasp = cube_start + [0.0, 0.0, 0.005]
        if not self._move("pregrasp", pregrasp, 1.0, 55, tolerance_m=0.005, stable_steps=1):
            self._fail("pregrasp")
            return None
        if not self._move("descend", grasp, 1.0, 40, tolerance_m=0.003, stable_steps=1):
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
        transit_cube = np.array([goal[0], goal[1], transit_height])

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

        if table_goal:
            release_position = self.last_observation["observation"][:3].copy()
            if not self._dwell("release", release_position, 1.0, 16):
                self._fail("release_horizon")
                return None
            retreat = release_position + [0.0, 0.0, 0.05]
            self._move("retreat", retreat, 1.0, 18, tolerance_m=0.007, stable_steps=1)

        while len(self.actions) < self.env.goal_spec.horizon:
            if table_goal:
                target = self.last_observation["observation"][:3]
                gripper = 1.0
            else:
                target = goal_gripper()
                gripper = -1.0
            self._step(self._action(target, gripper), "hold")

        final_error = float(np.linalg.norm(self.last_observation["achieved_goal"] - goal))
        stable_error = float(
            np.max(np.linalg.norm(np.asarray(self.achieved_goals[-10:]) - goal, axis=1))
        )
        released = float(self.last_observation["observation"][19]) > 80.0
        success = (
            final_error <= self.final_tolerance_m
            and stable_error <= self.final_tolerance_m
            and (released if table_goal else self.last_info["cube_gripper_contact"])
        )
        if not success:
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
                "action_mode": self.env.control_config.joint_action_mode,
                "control_config": asdict(self.env.control_config),
                "actuator": "mujoco_position",
                "actuator_kp": self.env.base.world.model.actuator_gainprm[
                    self.env.base.world.actuators, 0
                ].tolist(),
                "actuator_kv": (
                    -self.env.base.world.model.actuator_biasprm[self.env.base.world.actuators, 2]
                ).tolist(),
                "demonstrator": "acceleration_continuous_ik",
                "control_fps": self.env.task.fps,
                "command_history_steps": len(self.env.encoder.command_history),
                "max_joint_delta_rad": list(self.env.control_config.max_joint_delta_rad),
                "seed": seed,
                "success": True,
                "table_goal": table_goal,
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
