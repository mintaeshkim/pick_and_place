"""Joint targets and motion constraints shared by simulation and deployment."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from envs.so101_state.config import ControlConfig
from envs.so101_state.contracts import JointAction


@dataclass(frozen=True, slots=True)
class JointTarget:
    joint_target_deg: NDArray
    gripper_target: float


def braking_speed(
    distance_deg: NDArray, acceleration_step_deg_s: NDArray, dt: float, velocity_limit: NDArray
) -> NDArray:
    """Largest velocity whose discrete braking steps fit before a position bound."""
    distance = np.maximum(distance_deg, 0.0)
    step = acceleration_step_deg_s * dt
    count = np.maximum(1.0, np.ceil((np.sqrt(1.0 + 8.0 * distance / step) - 1.0) / 2.0))
    # Stopping distance is the sum of the remaining positive steps as velocity falls.
    maximum_step = distance / count + step * (count - 1.0) / 2.0
    return np.minimum(maximum_step / dt, velocity_limit)


class JointTargetController:
    """Integrate deltas from the last issued target with bounded command motion."""

    def __init__(self, config: ControlConfig):
        if config.fps <= 0:
            raise ValueError("command-relative joint targets require a positive control rate")
        self.config = config
        self.dt = 1.0 / config.fps
        self.velocity_limit = np.minimum(
            config.max_velocity_deg_s, np.rad2deg(config.max_joint_delta_rad) / self.dt
        )
        self.acceleration_step = np.asarray(config.max_acceleration_deg_s2) * self.dt
        self.low = np.asarray(config.joint_min_deg)
        self.high = np.asarray(config.joint_max_deg)
        limits = (self.velocity_limit, self.acceleration_step, self.low, self.high)
        if any(x.shape != (5,) or not np.isfinite(x).all() for x in limits) or (
            np.any(self.velocity_limit <= 0)
            or np.any(self.acceleration_step <= 0)
            or np.any(self.low >= self.high)
        ):
            raise ValueError("expected finite positive motion limits and ordered joint bounds")
        self.target_deg: NDArray | None = None
        self.velocity_deg_s = np.zeros(5)

    def reset(self, measured_deg: NDArray) -> None:
        measured = np.asarray(measured_deg, dtype=np.float64)
        if measured.shape != (5,) or not np.isfinite(measured).all():
            raise ValueError("initial target must contain five finite joint angles")
        self.target_deg = np.clip(measured, self.low, self.high)
        self.velocity_deg_s.fill(0.0)

    def propose(self, action: JointAction) -> JointTarget:
        if self.target_deg is None:
            raise RuntimeError("reset the joint target controller before sending commands")
        requested = action.as_vector()
        if not np.isfinite(requested).all():
            raise ValueError("joint action must be finite")
        lower = -braking_speed(
            self.target_deg - self.low, self.acceleration_step, self.dt, self.velocity_limit
        )
        upper = braking_speed(
            self.high - self.target_deg, self.acceleration_step, self.dt, self.velocity_limit
        )
        velocity = np.clip(
            requested[:5] / self.dt,
            np.maximum(lower, self.velocity_deg_s - self.acceleration_step),
            np.minimum(upper, self.velocity_deg_s + self.acceleration_step),
        )
        target = np.clip(self.target_deg + velocity * self.dt, self.low, self.high)
        opening = np.clip(requested[5], self.config.gripper_min, self.config.gripper_max)
        return JointTarget(target, float(opening))

    def commit(self, target_deg: NDArray) -> None:
        """Advance the reference after issuing the command successfully."""
        if self.target_deg is None:
            raise RuntimeError("reset the joint target controller before sending commands")
        self.velocity_deg_s = (target_deg - self.target_deg) / self.dt
        self.target_deg = target_deg.copy()


@dataclass(frozen=True, slots=True)
class SafetyResult:
    safe: bool
    reason: str = ""
    minimum_clearance_m: float = float("inf")
