"""Cartesian controller shared by MuJoCo training and real SO-101 deployment."""

from dataclasses import dataclass

import mujoco
import numpy as np
from numpy.typing import NDArray

from so101.config import ControlConfig
from so101.contracts import CartesianAction, JointAction
from so101.control import JointCommand, SafeJointController
from so101.kinematics import MujocoIK, MujocoPathChecker


@dataclass(frozen=True, slots=True)
class CartesianControlResult:
    ik_action: JointAction
    command: JointCommand
    ik_position_error_m: float
    ik_joint_scale: float


class CartesianController:
    """Convert one bounded Cartesian action into a safe joint position target."""

    def __init__(self, model: mujoco.MjModel, config: ControlConfig):
        self.ik = MujocoIK(model, config)
        self.safety = SafeJointController(
            config,
            MujocoPathChecker(model, config),
            rate_limit=False,
        )

    def reset(self) -> None:
        self.ik.reset()
        self.safety.reset()

    def command(self, measured: NDArray, action: CartesianAction) -> CartesianControlResult:
        measured = np.asarray(measured, dtype=np.float64)
        if measured.shape != (6,):
            raise ValueError("measured SO-101 state must have shape (6,)")
        ik_action = self.ik.solve(
            measured[:5],
            float(measured[5]),
            action.delta_position_m,
            action.gripper_target,
        )
        command = self.safety.command(
            measured[:5],
            float(measured[5]),
            ik_action,
            self.ik.previous_velocity_deg_s,
            self.ik.previous_command_deg,
        )
        self.ik.commit(command.joint_target_deg)
        return CartesianControlResult(
            ik_action,
            command,
            self.ik.last_position_error_m,
            self.ik.last_joint_scale,
        )
