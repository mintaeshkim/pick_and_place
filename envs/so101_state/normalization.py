"""One policy normalization contract shared by training and deployment."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from envs.so101_state.config import ControlConfig
from envs.so101_state.contracts import JointAction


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
        if action.shape != (JointAction.SIZE,) or not np.all(np.isfinite(action)):
            raise ValueError("normalized joint action must contain six finite values")
        action = np.clip(action, -1.0, 1.0)
        gripper = self.control.gripper_min + 0.5 * (action[5] + 1.0) * (
            self.control.gripper_max - self.control.gripper_min
        )
        return JointAction(action[:5] * self.max_delta_deg, float(gripper))

    def encode_action(self, action: JointAction) -> NDArray:
        gripper = (
            2.0
            * (action.gripper_target - self.control.gripper_min)
            / (self.control.gripper_max - self.control.gripper_min)
            - 1.0
        )
        normalized = np.append(action.delta_q_deg / self.max_delta_deg, gripper)
        if not np.all(np.isfinite(normalized)) or np.max(np.abs(normalized)) > 1.0 + 1e-5:
            raise ActionBoundsError("joint demonstration exceeds the policy action bounds")
        return np.clip(normalized, -1.0, 1.0).astype(np.float32)
