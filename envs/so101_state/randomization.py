"""Episode-level physics randomization shared by state and visual environments."""

import mujoco
import numpy as np

from envs.so101_state.simulation import World

DYNAMICS_DR_RANGES = {
    "cube_mass_scale": [0.8, 1.2],
    "contact_friction_scale": [0.75, 1.25],
}
ACTUATOR_DR_RANGES = {
    "kp_scale": [0.8, 1.2],
    "kd_scale": [0.8, 1.2],
}


class CubeDynamicsRandomization:
    def __init__(self, world: World):
        self.world = world
        model = world.model
        self.cube = model.body(world.cube_body)
        self.nominal_mass = self.cube.mass.item()
        self.nominal_inertia = self.cube.inertia.copy()
        frame_geoms = np.flatnonzero(model.geom_bodyid == world.frame_body)
        geoms = {world.cube_geom, world.table_geom, *world.gripper_geoms, *frame_geoms}
        self.geom_ids = sorted(geoms)
        self.nominal_friction = model.geom_friction[self.geom_ids].copy()

    def reset(self, rng: np.random.Generator) -> None:
        mass_scale = rng.uniform(*DYNAMICS_DR_RANGES["cube_mass_scale"])
        friction_scale = rng.uniform(*DYNAMICS_DR_RANGES["contact_friction_scale"])
        self.cube.mass[:] = self.nominal_mass * mass_scale
        self.cube.inertia[:] = self.nominal_inertia * mass_scale
        # Scale both sides so MuJoCo's geom priority and mixing preserve the factor.
        model = self.world.model
        model.geom_friction[self.geom_ids] = self.nominal_friction * friction_scale
        center, extent = model.stat.center.copy(), model.stat.extent
        mujoco.mj_setConst(model, self.world.data)
        model.stat.center[:] = center
        model.stat.extent = extent


class ActuatorRandomization:
    def __init__(self, world: World):
        self.model = world.model
        self.ids = world.actuators
        self.nominal_kp = self.model.actuator_gainprm[self.ids, 0].copy()
        self.nominal_kd = -self.model.actuator_biasprm[self.ids, 2].copy()

    def reset(self, rng: np.random.Generator) -> None:
        kp = self.nominal_kp * rng.uniform(*ACTUATOR_DR_RANGES["kp_scale"], size=self.ids.size)
        kd = self.nominal_kd * rng.uniform(*ACTUATOR_DR_RANGES["kd_scale"], size=self.ids.size)
        self.model.actuator_gainprm[self.ids, 0] = kp
        self.model.actuator_biasprm[self.ids, 1] = -kp
        self.model.actuator_biasprm[self.ids, 2] = -kd
