from pathlib import Path

import numpy as np
import pytest

from pick_and_place.so101.contracts import ARM_JOINTS
from pick_and_place.so101.measurements import (
    HardwareProfile,
    ResponseMetrics,
    analyze_step_response,
    pose_error_summary,
)


def test_step_response_metrics() -> None:
    time = np.linspace(0, 1, 101)
    value = np.piecewise(
        time,
        [time < 0.1, (time >= 0.1) & (time < 0.5), time >= 0.5],
        [0, lambda sample: 25 * (sample - 0.1), 10],
    )

    metrics = analyze_step_response(time, value, 0, 10)

    assert 0.13 <= metrics.onset_latency_s <= 0.15
    assert 0.30 <= metrics.rise_time_s <= 0.34
    assert 0.45 <= metrics.settle_time_s <= 0.50
    assert 24 <= metrics.peak_velocity <= 26


def test_pose_error_summary() -> None:
    expected = np.zeros((3, 3))
    estimated = np.array([[0.003, 0.004, 0], [0.006, 0.008, 0], [0, 0, 0]])

    summary = pose_error_summary(expected, estimated)

    assert summary["count"] == 3
    assert summary["max_error_m"] == 0.01


def test_hardware_profile_round_trip_and_control_config(tmp_path: Path) -> None:
    response = ResponseMetrics(0.04, 0.2, 0.4, 50, 200, 0.1)
    profile = HardwareProfile({joint: [response] for joint in ARM_JOINTS}, [response])
    path = tmp_path / "hardware.json"

    profile.save(path)
    control = HardwareProfile.load(path).control_config()

    assert control.max_velocity_deg_s == (40, 40, 40, 40, 40)
    assert control.max_acceleration_deg_s2 == (100, 100, 100, 100, 100)
    assert control.joint_command_latency_s == (0.04, 0.04, 0.04, 0.04, 0.04)
    assert control.gripper_command_latency_s == 0.04


def test_incomplete_hardware_profile_is_rejected() -> None:
    response = ResponseMetrics(float("nan"), 0.2, 0.4, 50, 200, 0.1)
    profile = HardwareProfile({joint: [response] for joint in ARM_JOINTS}, [response])

    with pytest.raises(ValueError, match="incomplete"):
        profile.control_config()
