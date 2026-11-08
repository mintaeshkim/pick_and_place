"""FK safety shield for already-feasible policy actions."""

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


class SafeJointController:
    def __init__(self, config: ControlConfig, checker: PathChecker):
        self.config = config
        self.checker = checker

    def reset(self) -> None:
        pass

    def _validate(self, q_measured_deg: NDArray, action: JointAction) -> None:
        target = np.asarray(q_measured_deg) + action.delta_q_deg
        tolerance = 1e-4
        if np.any(target < np.asarray(self.config.joint_min_deg) - tolerance) or np.any(
            target > np.asarray(self.config.joint_max_deg) + tolerance
        ):
            raise ValueError("policy action exceeds a joint position limit")
        if not self.config.gripper_min <= action.gripper_target <= self.config.gripper_max:
            raise ValueError("policy action exceeds a gripper limit")

    def command(
        self,
        q_measured_deg: NDArray,
        gripper_measured: float,
        action: JointAction,
    ) -> JointCommand:
        self._validate(q_measured_deg, action)
        candidate = np.asarray(q_measured_deg) + action.delta_q_deg
        gripper = action.gripper_target
        delta = candidate - q_measured_deg
        last_result = SafetyResult(False, "no safe command")

        for scale in np.linspace(1.0, 0.0, self.config.safety_scale_steps + 1):
            target = q_measured_deg + scale * delta
            result = self.checker.check_path(q_measured_deg, target, gripper_measured, gripper)
            last_result = result
            if result.safe:
                return JointCommand(
                    target, gripper, float(scale), bool(scale < 1.0), result
                )

        return JointCommand(q_measured_deg.copy(), gripper_measured, 0.0, True, last_result)
