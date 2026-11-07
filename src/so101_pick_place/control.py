"""Joint command limits and the deployment safety shield."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from so101_pick_place.config import ControlConfig
from so101_pick_place.contracts import JointAction


@dataclass(frozen=True, slots=True)
class SafetyResult:
    safe: bool
    reason: str = ""
    minimum_clearance_m: float = float("inf")


class PathChecker(Protocol):
    def check_path(
        self,
        q_start_deg: NDArray,
        q_target_deg: NDArray,
        gripper_start: float,
        gripper_target: float,
    ) -> SafetyResult: ...


@dataclass(frozen=True, slots=True)
class JointCommand:
    joint_target_deg: NDArray
    gripper_target: float
    safety_scale: float
    limited: bool
    safety: SafetyResult


class JointCommandLimiter:
    def __init__(self, config: ControlConfig):
        self.config = config
        self._previous_velocity = np.zeros(5, dtype=np.float64)

    def reset(self) -> None:
        self._previous_velocity[:] = 0.0

    def propose(self, q_measured_deg: NDArray, action: JointAction) -> tuple[NDArray, float, bool]:
        dt = 1.0 / self.config.fps
        requested_velocity = action.delta_q_deg / dt
        velocity_limit = np.asarray(self.config.max_velocity_deg_s)
        acceleration_step = np.asarray(self.config.max_acceleration_deg_s2) * dt

        velocity = np.clip(requested_velocity, -velocity_limit, velocity_limit)
        velocity = np.clip(
            velocity,
            self._previous_velocity - acceleration_step,
            self._previous_velocity + acceleration_step,
        )
        target = np.asarray(q_measured_deg) + velocity * dt
        target = np.clip(target, self.config.joint_min_deg, self.config.joint_max_deg)
        gripper = float(
            np.clip(action.gripper_target, self.config.gripper_min, self.config.gripper_max)
        )
        limited = (
            not np.allclose(target - q_measured_deg, action.delta_q_deg)
            or gripper != action.gripper_target
        )
        return target, gripper, limited

    def commit(self, q_measured_deg: NDArray, q_target_deg: NDArray) -> None:
        self._previous_velocity = (np.asarray(q_target_deg) - q_measured_deg) * self.config.fps


class SafeJointController:
    def __init__(self, config: ControlConfig, checker: PathChecker):
        self.config = config
        self.limiter = JointCommandLimiter(config)
        self.checker = checker

    def reset(self) -> None:
        self.limiter.reset()

    def command(
        self,
        q_measured_deg: NDArray,
        gripper_measured: float,
        action: JointAction,
    ) -> JointCommand:
        candidate, gripper, limited = self.limiter.propose(q_measured_deg, action)
        delta = candidate - q_measured_deg
        last_result = SafetyResult(False, "no safe command")

        for scale in np.linspace(1.0, 0.0, self.config.safety_scale_steps + 1):
            target = q_measured_deg + scale * delta
            result = self.checker.check_path(q_measured_deg, target, gripper_measured, gripper)
            last_result = result
            if result.safe:
                self.limiter.commit(q_measured_deg, target)
                return JointCommand(
                    target, gripper, float(scale), bool(limited or scale < 1.0), result
                )

        self.limiter.commit(q_measured_deg, q_measured_deg)
        return JointCommand(q_measured_deg.copy(), gripper_measured, 0.0, True, last_result)
