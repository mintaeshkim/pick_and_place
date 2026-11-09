"""Camera accuracy and actuator response metrics."""

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from so101.config import ControlConfig
from so101.contracts import ARM_JOINTS


@dataclass(frozen=True, slots=True)
class ResponseMetrics:
    """Legacy summary: onset_latency_s is t10, not a pure transport delay."""

    onset_latency_s: float
    rise_time_s: float
    settle_time_s: float
    peak_velocity: float
    peak_acceleration: float
    steady_state_error: float


def analyze_step_response(
    time_s: NDArray,
    value: NDArray,
    initial: float,
    target: float,
) -> ResponseMetrics:
    time_s = np.asarray(time_s, dtype=np.float64)
    value = np.asarray(value, dtype=np.float64)
    if len(time_s) < 3 or len(time_s) != len(value) or np.any(np.diff(time_s) <= 0):
        raise ValueError("response needs at least three samples with increasing timestamps")
    step = target - initial
    if abs(step) < 1e-6:
        raise ValueError("response target must differ from the initial value")

    progress = (value - initial) / step

    def crossing(level: float) -> float:
        indices = np.flatnonzero(progress >= level)
        return float(time_s[indices[0]]) if len(indices) else float("nan")

    onset = crossing(0.1)
    rise_end = crossing(0.9)
    tolerance = max(abs(step) * 0.05, 0.1)
    settle = float("nan")
    for index in range(len(value)):
        if np.all(np.abs(value[index:] - target) <= tolerance):
            settle = float(time_s[index])
            break

    velocity = np.diff(value) / np.diff(time_s)
    acceleration = np.diff(velocity) / np.diff(time_s[1:])
    return ResponseMetrics(
        onset,
        rise_end - onset,
        settle,
        float(np.max(np.abs(velocity))),
        float(np.max(np.abs(acceleration))) if len(acceleration) else 0.0,
        float(abs(value[-1] - target)),
    )


def pose_error_summary(expected: NDArray, estimated: NDArray) -> dict[str, float | int]:
    expected = np.asarray(expected)
    estimated = np.asarray(estimated)
    if expected.shape != estimated.shape or expected.ndim != 2 or expected.shape[1] != 3:
        raise ValueError("expected and estimated poses must both have shape (N, 3)")
    errors = np.linalg.norm(estimated - expected, axis=1)
    xy_errors = np.linalg.norm(estimated[:, :2] - expected[:, :2], axis=1)
    return {
        "count": len(errors),
        "median_error_m": float(np.median(errors)),
        "p95_error_m": float(np.percentile(errors, 95)),
        "max_error_m": float(np.max(errors)),
        "rmse_m": float(np.sqrt(np.mean(errors**2))),
        "xy_rmse_m": float(np.sqrt(np.mean(xy_errors**2))),
    }


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    joint_responses: dict[str, list[ResponseMetrics]]
    gripper_responses: list[ResponseMetrics]
    control_rate_hz: int = 30

    def save(self, path: str | Path) -> None:
        payload = {
            "schema_version": 1,
            "control_rate_hz": self.control_rate_hz,
            "joint_responses": {
                name: [asdict(response) for response in responses]
                for name, responses in self.joint_responses.items()
            },
            "gripper_responses": [asdict(response) for response in self.gripper_responses],
        }
        Path(path).write_text(json.dumps(payload, indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "HardwareProfile":
        payload = json.loads(Path(path).read_text())
        joints = {
            name: [ResponseMetrics(**response) for response in responses]
            for name, responses in payload["joint_responses"].items()
        }
        gripper = [ResponseMetrics(**response) for response in payload["gripper_responses"]]
        return cls(joints, gripper, payload["control_rate_hz"])

    def control_config(
        self,
        base: ControlConfig | None = None,
        velocity_margin: float = 0.8,
        acceleration_margin: float = 0.5,
    ) -> ControlConfig:
        base = base or ControlConfig(fps=self.control_rate_hz)
        missing = set(ARM_JOINTS) - self.joint_responses.keys()
        if missing:
            raise ValueError(f"profile has no measurements for {sorted(missing)}")
        if not self.gripper_responses:
            raise ValueError("profile has no gripper measurements")

        def finite_median(values: list[float]) -> float:
            finite = np.asarray(values)[np.isfinite(values)]
            return float(np.median(finite)) if len(finite) else float("nan")

        def median(joint: str, field: str) -> float:
            return finite_median([getattr(result, field) for result in self.joint_responses[joint]])

        velocity = tuple(velocity_margin * median(joint, "peak_velocity") for joint in ARM_JOINTS)
        acceleration = tuple(
            acceleration_margin * median(joint, "peak_acceleration") for joint in ARM_JOINTS
        )
        latency = tuple(median(joint, "onset_latency_s") for joint in ARM_JOINTS)
        gripper_latency = finite_median(
            [result.onset_latency_s for result in self.gripper_responses]
        )
        if not np.all(np.isfinite((*velocity, *acceleration, *latency, gripper_latency))):
            raise ValueError("profile contains incomplete joint responses")
        if min(*velocity, *acceleration) <= 0 or min(*latency, gripper_latency) < 0:
            raise ValueError("profile contains invalid response measurements")

        return replace(
            base,
            fps=self.control_rate_hz,
            max_velocity_deg_s=velocity,
            max_acceleration_deg_s2=acceleration,
            joint_command_latency_s=latency,
            gripper_command_latency_s=gripper_latency,
        )
