"""MuJoCo-backed FK checks used by both simulation and the real robot runtime."""

import mujoco
import numpy as np
from numpy.typing import NDArray

from so101.config import ControlConfig
from so101.contracts import ARM_JOINTS, JointAction
from so101.control import SafetyResult


class MujocoIK:
    """Iterative IK with the SO-101 gripper kept in a reachable preferred posture.

    The five arm joints cannot hold an arbitrary six-dimensional pose.  For the
    tabletop task we keep the arm-chain pitch constant and compensate base pan
    with wrist roll.  This leaves three independent joints for gripper xyz.
    """

    def __init__(self, model: mujoco.MjModel, config: ControlConfig):
        self.model = model
        self.config = config
        self.data = mujoco.MjData(model)
        self.qadr = np.array([model.joint(name).qposadr[0] for name in ARM_JOINTS])
        self.dadr = np.array([model.joint(name).dofadr[0] for name in ARM_JOINTS])
        self.gripper_qadr = model.joint("gripper").qposadr[0]
        self.gripper_range = model.jnt_range[model.joint("gripper").id].copy()
        self.gripper_site = model.site("gripperframe").id
        self.joint_low = np.deg2rad(np.asarray(config.joint_min_deg, dtype=np.float64))
        self.joint_high = np.deg2rad(np.asarray(config.joint_max_deg, dtype=np.float64))
        self.pitch = np.deg2rad(config.preferred_gripper_pitch_deg)
        self.roll_offset = np.deg2rad(config.preferred_gripper_roll_offset_deg)
        self.reduced_jacobian = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, -1.0, -1.0],
                [1.0, 0.0, 0.0],
            ]
        )
        self.last_position_error_m = float("inf")

    def _project(self, reduced: NDArray) -> NDArray:
        """Project the three independent joints into all five joint limits."""
        value = np.asarray(reduced, dtype=np.float64).copy()
        value[0] = np.clip(
            value[0],
            max(self.joint_low[0], self.joint_low[4] - self.roll_offset),
            min(self.joint_high[0], self.joint_high[4] - self.roll_offset),
        )
        value[1:] = np.clip(value[1:], self.joint_low[1:3], self.joint_high[1:3])

        sum_low = self.pitch - self.joint_high[3]
        sum_high = self.pitch - self.joint_low[3]
        desired_sum = float(np.clip(value[1] + value[2], sum_low, sum_high))
        value[2] = np.clip(desired_sum - value[1], self.joint_low[2], self.joint_high[2])
        value[1] = np.clip(desired_sum - value[2], self.joint_low[1], self.joint_high[1])
        return value

    def _configuration(self, reduced: NDArray) -> NDArray:
        pan, shoulder, elbow = self._project(reduced)
        return np.array(
            [
                pan,
                shoulder,
                elbow,
                self.pitch - shoulder - elbow,
                pan + self.roll_offset,
            ]
        )

    def _set_configuration(self, q_rad: NDArray, gripper_opening: float) -> None:
        self.data.qpos[self.qadr] = q_rad
        low, high = self.gripper_range
        self.data.qpos[self.gripper_qadr] = low + gripper_opening / 100.0 * (high - low)
        mujoco.mj_forward(self.model, self.data)

    def _position(self, reduced: NDArray, gripper_opening: float) -> tuple[NDArray, NDArray]:
        q_rad = self._configuration(reduced)
        self._set_configuration(q_rad, gripper_opening)
        return self.data.site_xpos[self.gripper_site].copy(), q_rad

    def solve(
        self,
        q_deg: NDArray,
        gripper_opening: float,
        delta_position_m: NDArray,
        gripper_target: float,
    ) -> JointAction:
        q_measured = np.deg2rad(np.asarray(q_deg, dtype=np.float64))
        self._set_configuration(q_measured, gripper_opening)
        target = self.data.site_xpos[self.gripper_site] + np.asarray(
            delta_position_m, dtype=np.float64
        )

        reduced = self._project(q_measured[:3])
        position, q_target = self._position(reduced, gripper_opening)
        best_error = float(np.linalg.norm(target - position))
        best_q = q_target.copy()
        damping = self.config.ik_damping
        step_limit = np.deg2rad(self.config.ik_step_limit_deg)

        for _ in range(self.config.ik_iterations):
            error = target - position
            if np.linalg.norm(error) <= self.config.ik_tolerance_m:
                break
            jacobian = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, self.data, jacobian, None, self.gripper_site)
            jacobian = jacobian[:, self.dadr] @ self.reduced_jacobian
            step = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + damping**2 * np.eye(3), error
            )
            norm = np.linalg.norm(step)
            if norm > step_limit:
                step *= step_limit / norm

            accepted = False
            for scale in (1.0, 0.5, 0.25, 0.125):
                candidate = self._project(reduced + scale * step)
                candidate_position, candidate_q = self._position(candidate, gripper_opening)
                candidate_error = float(np.linalg.norm(target - candidate_position))
                if candidate_error + 1e-9 < best_error:
                    reduced, position, q_target = candidate, candidate_position, candidate_q
                    best_error, best_q = candidate_error, candidate_q.copy()
                    accepted = True
                    break
            if not accepted:
                break

        self.last_position_error_m = best_error
        return JointAction(np.rad2deg(best_q - q_measured), gripper_target)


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
