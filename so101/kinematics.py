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
    tabletop task we prefer a top-down arm-chain pitch, relax it only where
    reachability requires, and compensate base pan with wrist roll.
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
        self.active_low = self.joint_low.copy()
        self.active_high = self.joint_high.copy()
        self.minimum_pitch = np.deg2rad(config.minimum_gripper_pitch_deg)
        self.preferred_pitch = np.deg2rad(config.preferred_gripper_pitch_deg)
        self.roll_offset = np.deg2rad(config.preferred_gripper_roll_offset_deg)
        self.reduced_jacobian = np.eye(5)
        self.last_position_error_m = float("inf")
        self.last_joint_scale = 1.0
        self.previous_velocity_deg_s = np.zeros(5, dtype=np.float64)
        self.previous_command_deg: NDArray | None = None

    def reset(self) -> None:
        self.previous_velocity_deg_s[:] = 0.0
        self.previous_command_deg = None

    def commit(self, q_command_deg: NDArray) -> None:
        """Remember the velocity of the command that was actually sent."""
        command = np.asarray(q_command_deg, dtype=np.float64)
        if self.previous_command_deg is None:
            self.previous_velocity_deg_s[:] = 0.0
        else:
            self.previous_velocity_deg_s = (command - self.previous_command_deg) * self.config.fps
        self.previous_command_deg = command.copy()

    def _project(self, reduced: NDArray) -> NDArray:
        """Project one IK step into the per-joint position and velocity bounds."""
        return np.clip(np.asarray(reduced, dtype=np.float64), self.active_low, self.active_high)

    @staticmethod
    def _braking_speed(
        distance_deg: NDArray,
        acceleration_step_deg_s: NDArray,
        dt: float,
        velocity_limit_deg_s: NDArray,
    ) -> NDArray:
        """Largest discrete-time velocity that can stop inside a joint bound."""
        low = np.zeros_like(distance_deg, dtype=np.float64)
        high = velocity_limit_deg_s.copy()
        for _ in range(24):
            velocity = 0.5 * (low + high)
            steps = np.ceil(velocity / acceleration_step_deg_s)
            stopping_distance = dt * (
                steps * velocity - acceleration_step_deg_s * steps * (steps - 1.0) / 2.0
            )
            fits = stopping_distance <= distance_deg
            low = np.where(fits, velocity, low)
            high = np.where(fits, high, velocity)
        return low

    def _configuration(self, reduced: NDArray) -> NDArray:
        return self._project(reduced)

    def _posture_error(self, q_rad: NDArray) -> tuple[float, float]:
        pitch = float(np.sum(q_rad[1:4]))
        target_pitch = max(self.minimum_pitch, self.preferred_pitch)
        pitch_error = target_pitch - pitch
        roll_error = q_rad[0] + self.roll_offset - q_rad[4]
        return pitch_error, roll_error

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
        q_measured_deg = np.asarray(q_deg, dtype=np.float64)
        q_measured = np.deg2rad(q_measured_deg)
        if self.previous_command_deg is None:
            self.previous_command_deg = q_measured_deg.copy()
        dt = 1.0 / self.config.fps
        velocity_limit = np.asarray(self.config.max_velocity_deg_s)
        acceleration_step = np.asarray(self.config.max_acceleration_deg_s2) * dt
        velocity_low = np.maximum(-velocity_limit, self.previous_velocity_deg_s - acceleration_step)
        velocity_high = np.minimum(velocity_limit, self.previous_velocity_deg_s + acceleration_step)
        distance_low = np.maximum(self.previous_command_deg - self.config.joint_min_deg, 0)
        distance_high = np.maximum(self.config.joint_max_deg - self.previous_command_deg, 0)
        braking_low = -self._braking_speed(
            distance_low,
            acceleration_step,
            dt,
            velocity_limit,
        )
        braking_high = self._braking_speed(
            distance_high,
            acceleration_step,
            dt,
            velocity_limit,
        )
        velocity_low = np.maximum(velocity_low, braking_low)
        velocity_high = np.minimum(velocity_high, braking_high)
        active_low_deg = np.maximum(
            self.config.joint_min_deg, self.previous_command_deg + velocity_low * dt
        )
        active_high_deg = np.minimum(
            self.config.joint_max_deg, self.previous_command_deg + velocity_high * dt
        )
        self.active_low = np.deg2rad(active_low_deg)
        self.active_high = np.deg2rad(active_high_deg)
        self._set_configuration(q_measured, gripper_opening)
        target = self.data.site_xpos[self.gripper_site] + np.asarray(
            delta_position_m, dtype=np.float64
        )

        reduced = self._project(q_measured)
        position, q_target = self._position(reduced, gripper_opening)
        best_error = float(np.linalg.norm(target - position))
        best_q = q_target.copy()
        best_feasible_q = best_q.copy() if best_error <= self.config.ik_tolerance_m else None
        pitch_error, roll_error = self._posture_error(reduced)
        best_feasible_pitch_error = (
            abs(pitch_error) + abs(roll_error) if best_feasible_q is not None else float("inf")
        )
        damping = self.config.ik_damping
        step_limit = np.deg2rad(self.config.ik_step_limit_deg)

        for _ in range(self.config.ik_iterations):
            error = target - position
            position_error = float(np.linalg.norm(error))
            pitch_error, roll_error = self._posture_error(reduced)
            posture_error = abs(pitch_error) + abs(roll_error)
            if position_error <= self.config.ik_tolerance_m and posture_error <= np.deg2rad(1):
                break
            jacobian = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, self.data, jacobian, None, self.gripper_site)
            jacobian = jacobian[:, self.dadr] @ self.reduced_jacobian
            inverse = jacobian.T @ np.linalg.inv(jacobian @ jacobian.T + damping**2 * np.eye(3))
            nullspace = np.eye(5) - inverse @ jacobian
            posture_step = 0.5 * np.array(
                [
                    -0.5 * roll_error,
                    pitch_error / 3,
                    pitch_error / 3,
                    pitch_error / 3,
                    0.5 * roll_error,
                ]
            )
            step = inverse @ error + nullspace @ posture_step
            norm = np.linalg.norm(step)
            if norm > step_limit:
                step *= step_limit / norm

            accepted = False
            for scale in (1.0, 0.5, 0.25, 0.125):
                candidate = self._project(reduced + scale * step)
                candidate_position, candidate_q = self._position(candidate, gripper_opening)
                candidate_error = float(np.linalg.norm(target - candidate_position))
                candidate_errors = self._posture_error(candidate)
                candidate_pitch_error = abs(candidate_errors[0]) + abs(candidate_errors[1])
                current_score = position_error + 0.001 * posture_error
                candidate_score = candidate_error + 0.001 * candidate_pitch_error
                position_bound = max(1.5 * self.config.ik_tolerance_m, 1.05 * position_error)
                if candidate_score + 1e-9 < current_score and candidate_error <= position_bound:
                    reduced, position, q_target = candidate, candidate_position, candidate_q
                    if candidate_error < best_error:
                        best_error, best_q = candidate_error, candidate_q.copy()
                    if (
                        candidate_error <= self.config.ik_tolerance_m
                        and candidate_pitch_error < best_feasible_pitch_error
                    ):
                        best_feasible_q = candidate_q.copy()
                        best_feasible_pitch_error = candidate_pitch_error
                    accepted = True
                    break
            if not accepted:
                break

        if best_feasible_q is not None:
            best_q = best_feasible_q
            self._set_configuration(best_q, gripper_opening)
            best_error = float(np.linalg.norm(target - self.data.site_xpos[self.gripper_site]))
        self.last_position_error_m = best_error
        delta_q_deg = np.rad2deg(best_q - q_measured)
        self.last_joint_scale = 1.0
        return JointAction(delta_q_deg, gripper_target)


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
        self.gripper_body = model.body("gripper").id
        self.robot_geoms = self._robot_collision_geoms()
        self.gripper_geoms = {
            geom
            for geom in self.robot_geoms
            if self._belongs_to_body(int(self.model.geom_bodyid[geom]), self.gripper_body)
        }

    def _belongs_to_body(self, body: int, ancestor: int) -> bool:
        while body:
            if body == ancestor:
                return True
            body = int(self.model.body_parentid[body])
        return False

    def _robot_collision_geoms(self) -> list[int]:
        base = self.model.body("base").id

        return [
            geom
            for geom in range(self.model.ngeom)
            if self.model.geom_contype[geom]
            and self.model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH
            and self._belongs_to_body(int(self.model.geom_bodyid[geom]), base)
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
                required = (
                    self.config.finger_table_clearance_m
                    if geom in self.gripper_geoms
                    else self.config.table_clearance_m
                )
                if distance < required:
                    name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom)
                    return SafetyResult(
                        False, f"{name or 'arm geom'} too close to table", minimum_clearance
                    )

        return SafetyResult(True, minimum_clearance_m=minimum_clearance)
