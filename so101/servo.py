"""Sampled position-servo model used by the MuJoCo environment."""

import numpy as np
from numpy.typing import NDArray

from so101.config import ServoConfig


class PositionServo:
    """Track absolute joint goals through a bounded reference and torque PD loop."""

    SIZE = 6

    def __init__(self, config: ServoConfig, timestep_s: float):
        self.dt = float(timestep_s)
        self.max_velocity = np.deg2rad(self._values(config.max_velocity_deg_s, "velocity"))
        self.max_acceleration = np.deg2rad(
            self._values(config.max_acceleration_deg_s2, "acceleration")
        )
        self.kp = self._values(config.kp_nm_rad, "kp")
        self.kd = self._values(config.kd_nm_s_rad, "kd")
        self.max_torque = self._values(config.max_torque_nm, "torque")
        self.profile_frequency = float(config.profile_frequency_hz)
        if self.dt <= 0 or np.any(self.max_velocity <= 0) or np.any(self.max_acceleration <= 0):
            raise ValueError("servo timestep, velocity, and acceleration must be positive")
        if (
            self.profile_frequency <= 0
            or np.any(self.kp <= 0)
            or np.any(self.kd < 0)
            or np.any(self.max_torque <= 0)
        ):
            raise ValueError("servo gains and torque limits must be positive")
        self.goal = np.zeros(self.SIZE)
        self.reference_position = np.zeros(self.SIZE)
        self.reference_velocity = np.zeros(self.SIZE)
        self.last_torque = np.zeros(self.SIZE)

    @classmethod
    def _values(cls, value: tuple[float, ...], name: str) -> NDArray:
        result = np.asarray(value, dtype=np.float64)
        if result.shape != (cls.SIZE,) or not np.all(np.isfinite(result)):
            raise ValueError(f"servo {name} must contain {cls.SIZE} finite values")
        return result

    def reset(self, position: NDArray) -> None:
        position = np.asarray(position, dtype=np.float64)
        if position.shape != (self.SIZE,):
            raise ValueError(f"servo position must have shape ({self.SIZE},)")
        self.goal = position.copy()
        self.reference_position = position.copy()
        self.reference_velocity.fill(0.0)
        self.last_torque.fill(0.0)

    def set_goal(self, position: NDArray) -> None:
        position = np.asarray(position, dtype=np.float64)
        if position.shape != (self.SIZE,):
            raise ValueError(f"servo goal must have shape ({self.SIZE},)")
        self.goal = position.copy()

    def step(self, position: NDArray, velocity: NDArray) -> NDArray:
        """Advance the internal motion profile once and return joint torque."""
        omega = 2.0 * np.pi * self.profile_frequency
        profile_acceleration = np.clip(
            omega**2 * (self.goal - self.reference_position)
            - 2.0 * omega * self.reference_velocity,
            -self.max_acceleration,
            self.max_acceleration,
        )
        next_velocity = np.clip(
            self.reference_velocity + profile_acceleration * self.dt,
            -self.max_velocity,
            self.max_velocity,
        )
        velocity_change = np.clip(
            next_velocity - self.reference_velocity,
            -self.max_acceleration * self.dt,
            self.max_acceleration * self.dt,
        )
        self.reference_velocity += velocity_change
        self.reference_position += self.reference_velocity * self.dt

        position = np.asarray(position, dtype=np.float64)
        velocity = np.asarray(velocity, dtype=np.float64)
        torque = self.kp * (self.reference_position - position) + self.kd * (
            self.reference_velocity - velocity
        )
        self.last_torque = np.clip(torque, -self.max_torque, self.max_torque)
        return self.last_torque.copy()
