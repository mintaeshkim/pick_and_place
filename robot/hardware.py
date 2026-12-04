"""Optional LeRobot adapter kept outside the simulator dependency path."""

import json
import os
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Self

import numpy as np
from numpy.typing import NDArray

from config import HORIZONTAL_ROLL_OFFSET_DEG, ControlConfig
from robot.control import ALL_JOINTS, HOME_POSE, JointAction, JointTargetController

HOME_MAX_TRAVEL_DEG = 45


class HomeTooFar(ValueError):
    """Automatic homing refused before sending; manual return is still possible."""


def follower_port(ports=None) -> str:
    """Only select the calibrated lab follower's USB adapter; never the first serial port."""
    if ports is None:
        try:
            from serial.tools.list_ports import comports
        except ImportError as error:
            raise RuntimeError(
                "Install hardware support: python -m pip install -e '.[hardware]'"
            ) from error
        ports = comports()
    ports = [
        p.device
        for p in ports
        if (p.vid, p.pid, p.serial_number) == (0x1A86, 0x55D3, "5B61032948")
        and not p.device.startswith("/dev/tty.")
    ]
    if len(ports) != 1:
        raise RuntimeError(
            "Expected one lab follower (USB serial 5B61032948); "
            "check USB or explicitly pass --port for your calibrated arm."
        )
    return ports[0]


def sudo_user():
    uid = os.environ.get("SUDO_UID")
    if uid in (None, "0") or getattr(os, "geteuid", lambda: -1)() != 0:
        return None
    import pwd

    return pwd.getpwuid(int(uid))


def _sudo_calibration_dir(role="robots/so_follower") -> Path | None:
    """Honor configured paths; otherwise read the original user's standard calibration."""
    user = sudo_user()
    if user and not any(
        k in os.environ
        for k in (
            "HF_LEROBOT_CALIBRATION",
            "HF_LEROBOT_HOME",
            "HF_HOME",
            "XDG_CACHE_HOME",
        )
    ):
        return Path(user.pw_dir) / ".cache/huggingface/lerobot/calibration" / role
    return None


def home_robot(
    robot,
    control: ControlConfig,
    *,
    execute=False,
    wrist_roll_deg=None,
    report=None,
    check_ready=None,
    clock=time.perf_counter_ns,
    sleep=time.sleep,
):
    """Return an empty, stationary arm to the sim start pose along a user-cleared joint path."""
    goal = np.asarray(HOME_POSE)
    if wrist_roll_deg is not None:
        if not control.joint_min_deg[4] <= wrist_roll_deg <= control.joint_max_deg[4]:
            raise ValueError("Wrist home is outside the configured joint limits")
        goal[4] = wrist_roll_deg
    elif control.link_wrist_to_pan:
        goal[4] = goal[0] + HORIZONTAL_ROLL_OFFSET_DEG
    report = {} if report is None else report  # Preserve partial progress on a fault.
    report.update(status="starting", target=goal.tolist(), commands_sent=0)
    started = clock()
    try:
        if control.fps != 25:
            raise ValueError("homing requires 25 Hz control")
        limiter = JointTargetController(control)
        low, high = (
            np.r_[limiter.low, control.gripper_min],
            np.r_[limiter.high, control.gripper_max],
        )

        def checked(value):
            value = np.asarray(value, dtype=float)
            if value.shape != (6,) or not np.all((low <= value) & (value <= high)):
                raise ValueError("invalid or out-of-bounds homing pose")
            return value

        def read_pose():
            pose = checked(robot.read()).copy()
            report["final_measured"] = pose.tolist()
            return pose

        checked(goal)
        initial = read_pose()
        if execute:
            sleep(0.2)
            still = read_pose()
            if np.any(np.abs(still - initial) > (1, 1, 1, 1, 1, 2)):
                raise RuntimeError("arm or gripper is moving before homing; let it stop first")
            initial = still
        report["initial_measured"] = initial.tolist()
        distance = np.abs(goal - initial)
        if np.any(distance[:5] > HOME_MAX_TRAVEL_DEG):
            raise HomeTooFar(
                f"more than {HOME_MAX_TRAVEL_DEG} degrees from home; reposition to a clear, nearer pose"
            )

        # For s(u) = 3u² - 2u³, max |s'| = 1.5 and max |s''| = 6. This also eases the gripper.
        speed = np.r_[np.minimum(limiter.velocity_limit, 15.0), 20.0]
        accel = np.r_[np.minimum(control.max_acceleration_deg_s2, 30.0), 40.0]
        duration = max(np.max(1.5 * distance / speed), np.max(np.sqrt(6 * distance / accel)))
        ticks = max(1, int(np.ceil(duration * control.fps)))
        report["planned_travel_s"] = ticks / control.fps
        if not execute:
            report["status"] = "preview"
            return report

        period = round(1e9 / control.fps)
        next_tick = clock()
        previous = initial
        settled = 0
        for i in range(ticks + 1 + 2 * control.fps):  # Allow 50 feedback samples to settle.
            sleep(max(0, next_tick - clock()) / 1e9)
            measured = read_pose()
            if np.any(np.abs(measured - previous) > (8, 8, 8, 8, 8, 12)):
                raise RuntimeError("arm or gripper is not following the homing target")
            if check_ready is not None:
                check_ready()
            now = clock()
            if now >= next_tick + period:
                raise RuntimeError("homing deadline missed before sending")
            if i <= ticks:
                u = i / ticks
                target = initial + (goal - initial) * (u * u * (3 - 2 * u))
                sent = robot.send(target)
                report["commands_sent"] += 1
                previous = checked(sent).copy()
                report["last_command"] = previous.tolist()
                if not np.allclose(previous, target, rtol=0, atol=0.5):
                    raise RuntimeError("driver changed the homing target")
                if clock() >= next_tick + period:
                    raise RuntimeError("homing deadline missed during send")
            else:
                # The servo holds the final command. Verify feedback, not the driver's echo.
                at_home = np.all(np.abs(measured - goal) <= (3, 3, 3, 3, 3, 5))
                settled = settled + 1 if at_home else 0
                if settled == 5:
                    report["status"] = "completed"
                    return report
            next_tick = now + period  # Never send a catch-up burst.
        raise RuntimeError("homing timed out before measured arm and gripper settled")
    except BaseException as exc:
        report.update(
            status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    finally:
        report["elapsed_s"] = (clock() - started) / 1e9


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
            calibration_dir=_sudo_calibration_dir(),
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
        try:
            self.robot.connect(calibrate=False)
            if not self.robot.is_calibrated:
                raise RuntimeError(
                    "Motor calibration does not match the saved follower calibration."
                )
        except BaseException:
            self.close()
            raise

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
            "driver_config": asdict(self.robot.config)
            | {"calibration_dir": str(self.robot.calibration_fpath.parent)},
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


class LeRobotLeader:
    """A calibrated, torque-free input device. It is never given a target."""

    def __init__(self, port, leader_id):
        from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

        self.arm = SO101Leader(
            SO101LeaderConfig(
                port=port,
                id=leader_id,
                use_degrees=True,
                calibration_dir=_sudo_calibration_dir("teleoperators/so_leader"),
            )
        )

    def __enter__(self):
        if not self.arm.calibration_fpath.is_file():
            raise FileNotFoundError(f"Calibrate the leader first: {self.arm.calibration_fpath}")
        try:
            self.arm.connect(calibrate=False)
            if not self.arm.is_calibrated:
                raise RuntimeError("Motor calibration does not match the saved leader calibration.")
        except BaseException:
            self.__exit__()
            raise
        return self

    def read(self):
        pose = self.arm.get_action()
        return np.array([pose[f"{j}.pos"] for j in ALL_JOINTS], dtype=float)

    def __exit__(self, *_):
        if self.arm.is_connected:
            self.arm.disconnect()
