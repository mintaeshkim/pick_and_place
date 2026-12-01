"""From a normalized policy action to a rate-limited joint target, in sim and on the arm."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from config import HORIZONTAL_ROLL_OFFSET_DEG, ControlConfig

ARM_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
ALL_JOINTS = (*ARM_JOINTS, "gripper")
# Simulation reset and hardware start pose: five joint angles (degrees), then opening (0–100).
HOME_POSE = (0.0, -43.0, 38.0, 55.0, 0.0, 30.0)


def _vector(value: NDArray | list[float] | tuple[float, ...], size: int, name: str) -> NDArray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {array.shape}")
    return array


@dataclass(frozen=True, slots=True)
class JointAction:
    """Five joint deltas in degrees and an absolute gripper opening target."""

    delta_q_deg: NDArray
    gripper_target: float

    SIZE = 6

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "delta_q_deg", _vector(self.delta_q_deg, len(ARM_JOINTS), "delta_q_deg")
        )

    @classmethod
    def from_array(cls, value: NDArray | list[float]) -> "JointAction":
        array = _vector(value, cls.SIZE, "action")
        return cls(array[:5], float(array[5]))

    def as_vector(self) -> NDArray:
        return np.append(self.delta_q_deg, self.gripper_target).astype(np.float32)


class ActionBoundsError(ValueError):
    """A demonstration command cannot be represented by the policy action bounds."""


@dataclass(frozen=True, slots=True)
class JointPolicyCodec:
    """Map normalized actions to joint command increments and gripper opening."""

    control: ControlConfig = field(default_factory=ControlConfig)

    @property
    def max_delta_deg(self) -> NDArray:
        return np.rad2deg(self.control.max_joint_delta_rad)

    def decode_action(self, action: NDArray) -> JointAction:
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (self.control.action_dim,) or not np.all(np.isfinite(action)):
            raise ValueError(f"expected {self.control.action_dim} finite normalized action values")
        action = np.clip(action, -1.0, 1.0)
        gripper = self.control.gripper_min + 0.5 * (action[-1] + 1.0) * (
            self.control.gripper_max - self.control.gripper_min
        )
        arm = action[:-1] * self.max_delta_deg[: len(action) - 1]
        if self.control.link_wrist_to_pan:
            arm = np.append(arm, arm[0])
        return JointAction(arm, float(gripper))

    def encode_action(self, action: JointAction) -> NDArray:
        gripper = (
            2.0
            * (action.gripper_target - self.control.gripper_min)
            / (self.control.gripper_max - self.control.gripper_min)
            - 1.0
        )
        normalized = np.append(action.delta_q_deg / self.max_delta_deg, gripper)
        if self.control.link_wrist_to_pan:
            if not np.isclose(action.delta_q_deg[4], action.delta_q_deg[0], atol=1e-5):
                raise ActionBoundsError("linked control has no independent wrist roll")
            normalized = normalized[[0, 1, 2, 3, 5]]
        if not np.all(np.isfinite(normalized)) or np.max(np.abs(normalized)) > 1.0 + 1e-5:
            raise ActionBoundsError("joint demonstration exceeds the policy action bounds")
        return np.clip(normalized, -1.0, 1.0).astype(np.float32)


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
        self.low = np.array(config.joint_min_deg, dtype=float)
        self.high = np.array(config.joint_max_deg, dtype=float)
        if config.link_wrist_to_pan:
            # A pan step must be legal for both the pan motor and the following roll motor.
            self.low[0] = max(self.low[0], self.low[4] - HORIZONTAL_ROLL_OFFSET_DEG)
            self.high[0] = min(self.high[0], self.high[4] - HORIZONTAL_ROLL_OFFSET_DEG)
            self.velocity_limit[0] = min(self.velocity_limit[[0, 4]])
            self.acceleration_step[0] = min(self.acceleration_step[[0, 4]])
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
        if self.config.link_wrist_to_pan and (
            not self.low[0] <= measured[0] <= self.high[0]
            or abs(measured[4] - measured[0] - HORIZONTAL_ROLL_OFFSET_DEG) > 6
        ):
            raise ValueError("linked wrist control requires the horizontal home pose first")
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
        lower = np.maximum(lower, self.velocity_deg_s - self.acceleration_step)
        upper = np.minimum(upper, self.velocity_deg_s + self.acceleration_step)
        velocity = np.clip(requested[:5] / self.dt, lower, upper)
        target = np.clip(self.target_deg + velocity * self.dt, self.low, self.high)
        if self.config.link_wrist_to_pan:
            # Normally exact. A small measured homing error must not cause a command jump.
            target[4] = np.clip(
                target[0] + HORIZONTAL_ROLL_OFFSET_DEG,
                self.target_deg[4] + lower[4] * self.dt,
                self.target_deg[4] + upper[4] * self.dt,
            )
        opening = np.clip(requested[5], self.config.gripper_min, self.config.gripper_max)
        return JointTarget(target, float(opening))

    def commit(self, target_deg: NDArray) -> None:
        """Advance the reference after issuing the command successfully."""
        if self.target_deg is None:
            raise RuntimeError("reset the joint target controller before sending commands")
        self.velocity_deg_s = (target_deg - self.target_deg) / self.dt
        self.target_deg = target_deg.copy()
