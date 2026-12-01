"""Judge the first release after a physical lift, without asking the policy for extra actions."""

import numpy as np

from config import GOAL_DISCOUNT
from task.world import FRAME_HEIGHT_M


class ControlledPlacement:
    def __init__(self, world, horizon):
        dt = world.model.opt.timestep
        self.deadline = horizon * world.substeps
        self.dwell_ticks = round(0.5 / dt)
        table = world.table_geom
        self.table_z = world.data.geom_xpos[table, 2] + (
            abs(world.data.geom_xmat[table].reshape(3, 3)[2]) @ world.model.geom_size[table]
        )
        self.tick = self.lift_tick = self.release_tick = self.landing_tick = self.confirm_tick = 0
        self.stable_since = 0
        self.failure = ""
        self.timeout = ""
        self.release_xy = None
        self.release_height = self.landing_xy_distance = 0.0

    @property
    def done(self):
        return bool(self.confirm_tick or self.failure or self.timeout)

    def advance(self, world, command, *, passive=False):
        """Advance one delayed absolute setpoint. The passive tail issues no policy delta."""
        n = min(world.substeps, self.deadline + self.dwell_ticks - self.tick)
        if not self.lift_tick:
            # Preserve the original bilateral lift test at 25 Hz. There is no release to
            # monitor before a qualifying lift, so this common case can use batched MuJoCo.
            world.apply(command, nstep=n)
            self.tick += n
            contacts = world.cube_contacts
            if (
                not passive
                and contacts & world.fixed_jaw_geoms
                and contacts & world.moving_jaw_geoms
                and world.cube_position[2] - world.cube_half_extents[2] - self.table_z
                > FRAME_HEIGHT_M
            ):
                self.lift_tick = self.tick
            if self.tick >= self.deadline:
                self.timeout = "no_release_by_10s" if self.lift_tick else "no_lift"
        else:
            world.apply(command, nstep=n, after_tick=lambda: self._sample(world))

    def _sample(self, w):
        self.tick += 1
        contacts = w.cube_contacts
        grip = bool(contacts & w.gripper_geoms)
        if grip and not self.release_tick and self.tick < self.deadline:
            return False
        xyz = w.data.geom_xpos[w.cube_geom]
        self.observe(
            grip,
            w.table_geom in contacts,
            w.cube_inside_frame,
            xyz[2] - w.cube_half_extents[2] - self.table_z,
            xyz[:2],
            w.cube_speed,
        )
        return self.done

    def observe(self, grip, floor, inside, height, xy, speed):
        """One post-lift physics sample; release and landing can occur on the same tick."""
        t = self.tick
        if not self.release_tick and not grip and t <= self.deadline:
            self.release_tick, self.release_height, self.release_xy = t, height, xy.copy()
            if not inside:
                self.failure = "release_outside"
            elif height > 0.010 + 1e-12:
                self.failure = "release_above_10mm"
        if (
            not self.done
            and self.release_tick
            and not self.landing_tick
            and floor
            and t <= self.deadline
        ):
            self.landing_tick = t
            self.landing_xy_distance = float(np.linalg.norm(xy - self.release_xy))
            if self.landing_xy_distance > 0.003 + 1e-12:
                self.failure = "release_to_landing_over_3mm"
            elif not inside:
                self.failure = "first_landing_outside"
        if self.landing_tick and not self.done:
            stable = inside and floor and not grip and speed <= 0.010
            self.stable_since = (self.stable_since or t) if stable else 0
            if self.stable_since and t - self.stable_since >= self.dwell_ticks:
                self.confirm_tick = t
        if t >= self.deadline and not self.done:
            if not self.release_tick:
                self.timeout = "no_release_by_10s"
            elif not self.landing_tick:
                self.timeout = "no_table_landing_by_10s"
            elif not self.stable_since or self.stable_since > self.deadline:
                self.timeout = "no_stable_0.5s"

    def failure_tail(self, steps_remaining):
        # The current step already costs -1. Fold the remaining absorbing -1s into
        # a terminal drop so failing fast cannot improve the discounted task return.
        return GOAL_DISCOUNT * (1 - GOAL_DISCOUNT**steps_remaining) / (1 - GOAL_DISCOUNT)
