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
