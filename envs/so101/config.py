"""Small, explicit configuration objects with deployment-safe defaults."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TaskConfig:
    fps: int = 25
    episode_seconds: float = 10.0
    cube_xy_low_m: tuple[float, float] = (0.16, -0.12)
    cube_xy_high_m: tuple[float, float] = (0.30, 0.12)
    goal_xyz_low_m: tuple[float, float, float] = (0.16, -0.12, 0.015)
    goal_xyz_high_m: tuple[float, float, float] = (0.30, 0.12, 0.20)
    air_goal_probability: float = 0.5
    air_goal_height_m: tuple[float, float] = (0.06, 0.20)
    table_goal_height_m: float = 0.015
    min_start_goal_distance_m: float = 0.05
    success_radius_m: float = 0.025
    goal_type: str = "point"  # Checkpoints predating frame placement omit this field.


@dataclass(frozen=True, slots=True)
class ControlConfig:
    fps: int = 25
    max_joint_delta_rad: tuple[float, ...] = (0.1,) * 5
    max_cartesian_velocity_m_s: tuple[float, float, float] = (0.20, 0.20, 0.20)
    ik_damping: float = 0.01
    ik_iterations: int = 24
    ik_tolerance_m: float = 0.001
    ik_step_limit_deg: float = 12.0
    minimum_gripper_pitch_deg: float = 35.0
    preferred_gripper_pitch_deg: float = 90.0
    preferred_gripper_roll_offset_deg: float = 0.0
    joint_min_deg: tuple[float, ...] = (-110.0, -100.0, -96.8, -95.0, -157.0)
    joint_max_deg: tuple[float, ...] = (110.0, 100.0, 96.8, 95.0, 163.0)
    max_velocity_deg_s: tuple[float, ...] = (60.0, 60.0, 60.0, 60.0, 90.0)
    max_acceleration_deg_s2: tuple[float, ...] = (180.0, 180.0, 180.0, 180.0, 270.0)
    joint_command_latency_s: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
    gripper_command_latency_s: float = 0.0
    gripper_min: float = 0.0
    gripper_max: float = 100.0
    table_clearance_m: float = 0.003
    finger_table_clearance_m: float = 0.0005
    path_samples: int = 8
    safety_scale_steps: int = 8
    workspace_low_m: tuple[float, float, float] = (0.05, -0.28, 0.005)
    workspace_high_m: tuple[float, float, float] = (0.40, 0.28, 0.45)
    joint_delta_reference: str = "command"

    def __post_init__(self) -> None:
        if self.joint_delta_reference != "command":
            raise ValueError("SO-101 actions are relative to the previous command")

    @property
    def joint_action_mode(self) -> str:
        return f"joint_delta_{self.joint_delta_reference}+absolute_gripper"


@dataclass(frozen=True, slots=True)
class VisionConfig:
    cube_size_m: float = 0.03
    red_hue_low: tuple[int, int] = (0, 10)
    red_hue_high: tuple[int, int] = (170, 179)
    saturation_min: int = 100
    value_min: int = 60
    min_area_px: float = 30.0
