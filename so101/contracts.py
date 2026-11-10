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

    JOINT_POSITION = slice(5, 10)
    JOINT_VELOCITY = slice(10, 15)
    GRIPPER_OPENING = 15
    GRIPPER_POSITION = slice(16, 19)
    CORE_SIZE = 19
    GOAL_SIZE = 3
    SIZE = CORE_SIZE + GOAL_SIZE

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

    def as_vector(self) -> NDArray:
        return np.concatenate(
            (
                self.cube.position_m,
                [float(self.cube.detected), self.cube.confidence],
                self.joint_position_deg,
                self.joint_velocity_deg_s,
                [self.gripper_opening],
                self.gripper_position_m,
                self.goal_xyz_m,
            ),
            dtype=np.float32,
        )

    @classmethod
    def from_vector(cls, value: NDArray, timestamp_s: float = 0.0) -> "Observation":
        value = _vector(value, cls.SIZE, "observation")
        return cls(
            CubeEstimate(value[:3], bool(value[3]), float(value[4])),
            value[cls.JOINT_POSITION],
            value[cls.JOINT_VELOCITY],
            float(value[cls.GRIPPER_OPENING]),
            value[cls.GRIPPER_POSITION],
            value[-cls.GOAL_SIZE :],
            timestamp_s,
        )


@dataclass(frozen=True, slots=True)
class CartesianAction:
    """Gripper translation in metres plus an absolute gripper target in [0, 100]."""

    delta_position_m: NDArray
    gripper_target: float

    SIZE = 4

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "delta_position_m",
            _vector(self.delta_position_m, 3, "delta_position_m"),
        )

    @classmethod
    def from_array(cls, value: NDArray | list[float]) -> "CartesianAction":
        array = _vector(value, cls.SIZE, "action")
        return cls(array[:3], float(array[3]))

    def as_vector(self) -> NDArray:
        return np.append(self.delta_position_m, self.gripper_target).astype(np.float32)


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
