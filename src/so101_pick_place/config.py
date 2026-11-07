"""Small, explicit configuration objects with deployment-safe defaults."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TaskConfig:
    fps: int = 30
    episode_seconds: float = 30.0
    cube_xy_low_m: tuple[float, float] = (0.16, -0.12)
    cube_xy_high_m: tuple[float, float] = (0.30, 0.12)
    goal_xy_low_m: tuple[float, float] = (0.16, -0.12)
    goal_xy_high_m: tuple[float, float] = (0.30, 0.12)
    min_start_goal_distance_m: float = 0.07
    success_radius_m: float = 0.01
    success_hold_seconds: float = 0.5
    settled_speed_m_s: float = 0.01
    released_gripper_opening: float = 60.0
    lift_height_m: float = 0.045


@dataclass(frozen=True, slots=True)
class CurriculumConfig:
    """Reset mixture ordered as place, grasp, and full-task episodes."""

    stage_weights: tuple[float, float, float] = (0.0, 0.0, 1.0)
    grasped_gripper_opening: float = 16.0
    approach_gripper_opening: float = 70.0
    place_height_m: tuple[float, float] = (0.055, 0.09)
    place_goal_distance_m: tuple[float, float] = (0.025, 0.06)
    grasp_goal_distance_m: tuple[float, float] | None = None
    full_goal_distance_m: tuple[float, float] | None = None
    full_start_blend: float = 1.0
    full_random_task: bool = True


@dataclass(frozen=True, slots=True)
class ControlConfig:
    fps: int = 30
    joint_min_deg: tuple[float, ...] = (-110.0, -100.0, -96.8, -95.0, -157.0)
    joint_max_deg: tuple[float, ...] = (110.0, 100.0, 96.8, 95.0, 163.0)
    max_velocity_deg_s: tuple[float, ...] = (60.0, 60.0, 60.0, 60.0, 90.0)
    max_acceleration_deg_s2: tuple[float, ...] = (180.0, 180.0, 180.0, 180.0, 270.0)
    joint_command_latency_s: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
    gripper_command_latency_s: float = 0.0
    gripper_min: float = 0.0
    gripper_max: float = 100.0
    table_clearance_m: float = 0.003
    path_samples: int = 8
    safety_scale_steps: int = 8
    workspace_low_m: tuple[float, float, float] = (0.05, -0.28, 0.005)
    workspace_high_m: tuple[float, float, float] = (0.40, 0.28, 0.45)


@dataclass(frozen=True, slots=True)
class VisionConfig:
    cube_size_m: float = 0.03
    red_hue_low: tuple[int, int] = (0, 10)
    red_hue_high: tuple[int, int] = (170, 179)
    saturation_min: int = 100
    value_min: int = 60
    min_area_px: float = 30.0
