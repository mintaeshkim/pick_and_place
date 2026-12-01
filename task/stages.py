"""Ordered success criteria. This observer never chooses, delays or overrides an action."""

from dataclasses import dataclass

import numpy as np

OPEN_MIN = 50.0  # measured opening and issued setpoint, on the 0–100 scale
DOWN_Z_MIN = np.cos(np.deg2rad(20))  # gripper's local -Z points down the fingers
MAX_XY_SPEED = 0.050  # m/s; 2 mm per 25 Hz tick, with no limit on downward approach speed
HOLD_TICKS = 2


def grasp_windows(world, tcp, cube):
    """Return open-approach and close windows from the actual jaw geometry, not the IK target."""
    half = world.model.geom_size[world.cube_geom, 0]
    fixed, moving = world.data.geom_xpos[world.jaw_tips, :2]
    span = moving - fixed
    offset = cube[:2] - fixed
    length_sq = span @ span
    along = offset @ span
    across = offset[0] * span[1] - offset[1] * span[0]
    centered = (
        world.data.xmat[world.gripper_body, 8] >= DOWN_Z_MIN
        and np.linalg.norm(tcp[:2] - cube[:2]) <= half
        and length_sq > 1e-10
        and 0 <= along <= length_sq
        and across**2 <= half**2 * length_sq
    )
    dz = tcp[2] - cube[2]
    return bool(centered and -half <= dz <= 3 * half), bool(centered and abs(dz) <= half)


@dataclass
class PlacementProgress:
    phase: str = "align"
    aligned_at: int = 0  # first milestone in this episode; zero means never
    grasped_at: int = 0
    lifted_at: int = 0
    carried_at: int = 0
    align_ticks: int = 0
    lift_ticks: int = 0
    was_at_cube: bool = False
    closing: bool = False
    pinched: bool = False
    carried: bool = False
    last_close: bool = False
    last_retry: str = ""

    def retry(self, why):
        self.phase = "align"
        self.align_ticks = self.lift_ticks = 0
        self.was_at_cube = self.closing = self.pinched = self.carried = False
        self.last_retry = why

    def advance(
        self,
        step,
        *,
        aligned,
        at_cube,
        steady,
        close,
        bilateral,
        lifted,
        over_frame,
        dropped_outside,
    ):
        # The actor issued this action from the PREVIOUS observation. Never justify an
        # early close with a better pose reached later during the 40 ms command delay.
        can_start_close = self.was_at_cube
        self.was_at_cube = at_cube and steady
        close_edge = close and not self.last_close
        self.last_close = close
        if self.phase == "carry_place":
            if dropped_outside:
                self.retry("dropped_outside")
            elif not self.carried and not bilateral:
                self.retry("released_before_frame")
        elif self.phase == "align":
            if close_edge:
                self.last_retry = "closed_before_alignment"
            self.align_ticks = self.align_ticks + 1 if aligned and steady else 0
            if self.align_ticks >= HOLD_TICKS:
                self.phase = "pick"
                self.aligned_at = self.aligned_at or step
        elif not close:
            if self.closing or not aligned:
                self.retry("lost_alignment_or_reopened")
        elif not self.closing and not (can_start_close and steady):
            self.retry("closed_before_grasp_window")
        elif not self.pinched and not at_cube:
            self.retry("left_grasp_window_before_contact")
        elif self.pinched and not bilateral:
            self.retry("lost_grasp_before_lift")
        else:
            self.closing = True
            if bilateral:
                self.pinched = True
                self.grasped_at = self.grasped_at or step
            self.lift_ticks = self.lift_ticks + 1 if bilateral and lifted else 0
            if self.lift_ticks >= HOLD_TICKS:
                self.phase = "carry_place"
                self.lifted_at = self.lifted_at or step
        if self.phase == "carry_place" and bilateral and over_frame:
            self.carried = True
            self.carried_at = self.carried_at or step
