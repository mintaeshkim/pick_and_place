"""MuJoCo-backed FK checks used by both simulation and the real robot runtime."""

import mujoco
import numpy as np
from numpy.typing import NDArray

from so101_pick_place.config import ControlConfig
from so101_pick_place.contracts import ARM_JOINTS
from so101_pick_place.control import SafetyResult


class MujocoPathChecker:
    def __init__(self, model: mujoco.MjModel, config: ControlConfig):
        self.model = model
        self.config = config
        self.data = mujoco.MjData(model)
        self.qadr = np.array([model.joint(name).qposadr[0] for name in ARM_JOINTS])
        self.gripper_joint = model.joint("gripper").id
        self.gripper_qadr = model.joint("gripper").qposadr[0]
        self.gripper_range = model.jnt_range[self.gripper_joint].copy()
        self.table_geom = model.geom("table").id
        self.gripper_site = model.site("gripperframe").id
        self.robot_geoms = self._robot_collision_geoms()

    def _robot_collision_geoms(self) -> list[int]:
        base = self.model.body("base").id

        def belongs_to_robot(body: int) -> bool:
            while body:
                if body == base:
                    return True
                body = int(self.model.body_parentid[body])
            return False

        return [
            geom
            for geom in range(self.model.ngeom)
            if self.model.geom_contype[geom]
            and self.model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH
            and belongs_to_robot(int(self.model.geom_bodyid[geom]))
        ]

    def _table_clearance(self, geom: int) -> float:
        """Lowest point of a primitive collision geom relative to the flat table top."""
        rotation = self.data.geom_xmat[geom].reshape(3, 3)
        size = self.model.geom_size[geom]
        kind = self.model.geom_type[geom]
        axis_z = abs(rotation[2, 2])

        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            extent = float(np.abs(rotation[2]) @ size)
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            extent = float(size[0])
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            extent = float(size[1] * axis_z + size[0])
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            extent = float(size[1] * axis_z + size[0] * np.sqrt(1 - axis_z**2))
        elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            extent = float(np.linalg.norm(rotation[2] * size))
        else:
            extent = float(self.model.geom_rbound[geom])

        table_top = (
            self.data.geom_xpos[self.table_geom, 2] + self.model.geom_size[self.table_geom, 2]
        )
        return float(self.data.geom_xpos[geom, 2] - extent - table_top)

    def _set_configuration(self, q_deg: NDArray, gripper_opening: float) -> None:
        self.data.qpos[self.qadr] = np.deg2rad(q_deg)
        low, high = self.gripper_range
        self.data.qpos[self.gripper_qadr] = low + gripper_opening / 100.0 * (high - low)
        mujoco.mj_forward(self.model, self.data)

    def check_path(
        self,
        q_start_deg: NDArray,
        q_target_deg: NDArray,
        gripper_start: float,
        gripper_target: float,
    ) -> SafetyResult:
        minimum_clearance = float("inf")
        workspace_low = np.asarray(self.config.workspace_low_m)
        workspace_high = np.asarray(self.config.workspace_high_m)

        for alpha in np.linspace(0.0, 1.0, self.config.path_samples + 1):
            q = q_start_deg + alpha * (q_target_deg - q_start_deg)
            gripper = gripper_start + alpha * (gripper_target - gripper_start)
            self._set_configuration(q, gripper)

            position = self.data.site_xpos[self.gripper_site]
            if np.any(position < workspace_low) or np.any(position > workspace_high):
                return SafetyResult(False, "gripper outside workspace", minimum_clearance)

            for geom in self.robot_geoms:
                distance = self._table_clearance(geom)
                minimum_clearance = min(minimum_clearance, float(distance))
                if distance < self.config.table_clearance_m:
                    name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom)
                    return SafetyResult(
                        False, f"{name or 'arm geom'} too close to table", minimum_clearance
                    )

        return SafetyResult(True, minimum_clearance_m=minimum_clearance)
