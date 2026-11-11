"""Data shared by simulation, training, and robot deployment."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

ARM_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
ALL_JOINTS = (*ARM_JOINTS, "gripper")


def _vector(value: NDArray | list[float] | tuple[float, ...], size: int, name: str) -> NDArray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {array.shape}")
    return array


@dataclass(frozen=True, slots=True)
class CubeEstimate:
    """Cube center in the table frame, estimated from camera measurements."""

    position_m: NDArray
    detected: bool
    confidence: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "position_m", _vector(self.position_m, 3, "position_m"))


@dataclass(frozen=True, slots=True)
class Observation:
    """One deployable policy observation; history is stacked outside this contract."""

    cube: CubeEstimate
    joint_position_deg: NDArray
    joint_velocity_deg_s: NDArray
    gripper_opening: float
    gripper_position_m: NDArray
    goal_xyz_m: NDArray
    timestamp_s: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "joint_position_deg",
            _vector(self.joint_position_deg, len(ARM_JOINTS), "joint_position_deg"),
        )
        object.__setattr__(
            self,
            "joint_velocity_deg_s",
            _vector(
                self.joint_velocity_deg_s,
                len(ARM_JOINTS),
                "joint_velocity_deg_s",
            ),
        )
        object.__setattr__(
            self, "gripper_position_m", _vector(self.gripper_position_m, 3, "gripper_position_m")
        )
        object.__setattr__(self, "goal_xyz_m", _vector(self.goal_xyz_m, 3, "goal_xyz_m"))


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
