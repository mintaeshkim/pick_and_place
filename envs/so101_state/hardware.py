"""Optional LeRobot adapter kept outside the simulator dependency path."""

import json
from dataclasses import asdict
from importlib.metadata import version
from typing import Self

import numpy as np
from numpy.typing import NDArray

from envs.so101_state.contracts import ALL_JOINTS, JointAction
from envs.so101_state.control import JointTargetController


class LeRobotSO101:
    def __init__(self, port: str, robot_id: str, disable_torque_on_disconnect: bool = True):
        try:
            from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        except ImportError as error:
            raise ImportError(
                "install hardware support with: pip install -e '.[hardware]'"
            ) from error

        config = SO101FollowerConfig(
            port=port,
            id=robot_id,
            use_degrees=True,
            max_relative_target=None,
            disable_torque_on_disconnect=disable_torque_on_disconnect,
        )
        self.robot = SO101Follower(config)

    def connect(self) -> None:
        if not self.robot.calibration_fpath.is_file():
            raise FileNotFoundError(
                f"LeRobot calibration is missing: {self.robot.calibration_fpath}. "
                "Run the standard SO-101 calibration first."
            )
        self.robot.connect(calibrate=False)

    def read(self) -> NDArray:
        observation = self.robot.get_observation()
        return np.array([observation[f"{joint}.pos"] for joint in ALL_JOINTS], dtype=np.float64)

    def send(self, target: NDArray) -> NDArray:
        target = np.asarray(target, dtype=np.float64)
        if target.shape != (6,) or not np.isfinite(target).all():
            raise ValueError("target must contain six finite joint/opening values")
        sent = self.robot.send_action(
            {f"{joint}.pos": float(value) for joint, value in zip(ALL_JOINTS, target, strict=True)}
        )
        return np.array([sent[f"{joint}.pos"] for joint in ALL_JOINTS], dtype=np.float64)

    def send_joint_action(self, action: JointAction, controller: JointTargetController) -> NDArray:
        """Send one command-relative action using the simulator's command rule."""
        command = controller.propose(action)
        sent = self.send(np.r_[command.joint_target_deg, command.gripper_target])
        controller.commit(sent[:5])
        return sent

    def metadata(self) -> dict:
        return {
            "lerobot_version": version("lerobot"),
            "driver_config": asdict(self.robot.config),
            "calibration": json.loads(self.robot.calibration_fpath.read_text()),
        }

    def close(self) -> None:
        if self.robot.is_connected:
            self.robot.disconnect()

    def __enter__(self) -> Self:
        self.connect()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
