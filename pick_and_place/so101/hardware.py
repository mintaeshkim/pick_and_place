"""Optional LeRobot adapter kept outside the simulator dependency path."""

from typing import Self

import numpy as np
from numpy.typing import NDArray

from pick_and_place.so101.env import ALL_JOINTS


class LeRobotSO101:
    def __init__(self, port: str, robot_id: str):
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

    def send(self, target: NDArray) -> None:
        self.robot.send_action(
            {f"{joint}.pos": float(value) for joint, value in zip(ALL_JOINTS, target, strict=True)}
        )

    def close(self) -> None:
        if self.robot.is_connected:
            self.robot.disconnect()

    def __enter__(self) -> Self:
        self.connect()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
