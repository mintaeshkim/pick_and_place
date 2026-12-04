"""Small, explicit configuration objects with deployment-safe defaults."""

from dataclasses import dataclass, replace

COMMAND_HISTORY_STEPS = 2
DEFAULT_NUM_ENVS = 8
DEFAULT_SCENE = "vision"
LEGACY_XML = "so101.xml"
SYSID_XML = "so101_sysid_40ms.xml"
LEGACY_PLACEMENT = "lift_place_v1"
ORDERED_PLACEMENT = "align_pick_place_v1"
CONTROLLED_PLACEMENT = "controlled_landing_v1"
GOAL_DISCOUNT = 0.98
HORIZONTAL_ROLL_OFFSET_DEG = -90.0
FIXED_FRAME_GOAL_M = (0.176, 0.0, 0.015)  # Near table edge x=-0.024 m, mount centreline y=0.
TABLE_HEIGHTS_MM = (0, 5, 10)
# Render metadata fallback for older exported policies and demo caches.
LEGACY_RENDER_CONFIG = {"msaa_samples": 4, "shadows": True}


@dataclass(frozen=True, slots=True)
class GoalSpec:
    observation_dim: int = 37
    goal_dim: int = 3
    action_dim: int = 6
    horizon: int = 250
    success_radius: float = (
        0.025  # Serialized for compatibility; placement uses the physical opening.
    )
    terminal_success: bool = True

    @property
    def state_dim(self) -> int:
        return self.observation_dim + self.goal_dim


SO101_GOAL_SPEC = GoalSpec()
STATE_PHASES = ("align", "pick", "carry_place")  # one-hot order for the state-only ablation
PHASE_GOAL_SPEC = replace(
    SO101_GOAL_SPEC, observation_dim=SO101_GOAL_SPEC.observation_dim + len(STATE_PHASES)
)


@dataclass(frozen=True, slots=True)
class TaskConfig:
    fps: int = 25
    episode_seconds: float = 10.0
    cube_xy_low_m: tuple[float, float] = (0.16, -0.12)
    cube_xy_high_m: tuple[float, float] = (0.30, 0.12)
    goal_xyz_low_m: tuple[float, float, float] = FIXED_FRAME_GOAL_M
    goal_xyz_high_m: tuple[float, float, float] = FIXED_FRAME_GOAL_M
    table_goal_height_m: float = 0.015
    fixed_frame: bool = True
    success_radius_m: float = 0.025
    # The next three keys keep historical teacher and rollout metadata readable.
    air_goal_probability: float = 0.0
    air_goal_height_m: tuple[float, float] = (0.06, 0.20)
    min_start_goal_distance_m: float = 0.05
    goal_type: str = "frame"
    initial_yaw_range_deg: float = 5.0  # Only the cube rotates in the fixed-frame task.
    robot_xml: str = LEGACY_XML
    placement_rule: str = LEGACY_PLACEMENT
    exclude_far_starts: bool = False  # Historical datasets and policies use all four sides.
    home_wrist_roll_deg: float = HORIZONTAL_ROLL_OFFSET_DEG
    table_heights_mm: tuple[int, ...] = (0,)  # Historical datasets have a fixed tabletop.

    @classmethod
    def from_saved(cls, settings):
        # Policies written before the SysID model existed had no XML field.
        defaults = (
            {}
            if settings.get("fixed_frame")
            else {
                "fixed_frame": False,
                "home_wrist_roll_deg": 0.0,
                "initial_yaw_range_deg": 0.0,
                "goal_xyz_low_m": (0.22, -0.04, 0.015),
                "goal_xyz_high_m": (0.26, 0.04, 0.015),
            }
        )
        return cls(
            **{
                **defaults,
                "robot_xml": LEGACY_XML,
                "placement_rule": LEGACY_PLACEMENT,
                **settings,
                "table_heights_mm": tuple(settings.get("table_heights_mm", (0,))),
            }
        )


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
    # Retained as serialized fields for the existing teacher; no runtime FK shield.
    table_clearance_m: float = 0.003
    finger_table_clearance_m: float = 0.0005
    path_samples: int = 8
    safety_scale_steps: int = 8
    workspace_low_m: tuple[float, float, float] = (0.05, -0.28, 0.005)
    workspace_high_m: tuple[float, float, float] = (0.40, 0.28, 0.45)
    joint_delta_reference: str = "command"
    link_wrist_to_pan: bool = False  # Older actors independently command all five arm joints.

    def __post_init__(self) -> None:
        if self.joint_delta_reference != "command":
            raise ValueError("SO-101 actions are relative to the previous command")

    @property
    def action_dim(self) -> int:
        return 5 if self.link_wrist_to_pan else 6

    @property
    def joint_action_mode(self) -> str:
        if self.link_wrist_to_pan:
            return "joint_delta_command+pan_linked_roll_minus90+absolute_gripper"
        return f"joint_delta_{self.joint_delta_reference}+absolute_gripper"


@dataclass(frozen=True, slots=True)
class RLPDConfig:
    hidden_dims: tuple[int, ...] = (256, 256)
    gamma: float = GOAL_DISCOUNT
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    initial_alpha: float = 0.2
    target_entropy: float | None = None
    log_std_min: float = -5.0
    log_std_max: float = 2.0
    num_critics: int = 10
    target_subset_size: int = 2
    utd_ratio: int = 1  # Also recorded in historical actor files (inference only).


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    total_steps: int = 1_000_000
    replay_capacity: int = 50_000
    batch_size: int = 256
    random_steps: int = 5_000
    update_after: int = 5_000
    checkpoint_interval: int = 5_000
    evaluation_interval: int = 10_000
    evaluation_episodes: int = 100
    seed: int = 0

    @classmethod
    def for_stage(cls, stage: str, *, linked_wrist=False):
        if stage == "state":
            return cls(total_steps=1_000_000, replay_capacity=1_000_000, evaluation_interval=5_000)
        if stage == "rgb":
            return cls(total_steps=3_000_000 if linked_wrist else 2_000_000)
        if stage == "rgbd":
            return cls()
        raise ValueError(f"unknown training stage: {stage}")
