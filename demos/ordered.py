"""A simulation expert: move to IK waypoints, but close and lift on measured events only."""

import mujoco
import numpy as np

# Open enough to straddle the cube, without a full-speed swing from maximum opening.
OPEN = 0.30  # normalized action: 65/100 opening
HOLD = -0.70  # 15/100; keep the same grip for lift and transport
RELEASE_RETREAT_M = 0.015


class OrderedPickPlace:
    def __init__(self, env, step):
        self.env, self.world, self.step = env, env.world, step
        self.fk = mujoco.MjData(self.world.model)  # IK must never write to the live simulation.
        self.done = False

    def joint_target(self, xyz, pitch_deg, roll_deg):
        """Find a stationary arm target: TCP position, downward pitch and jaw direction."""
        w, data = self.world, self.fk
        q = np.deg2rad(w.joint_state()[:5])
        control = self.env.control_config
        bounds = np.asarray([control.joint_min_deg, control.joint_max_deg])
        pitch, roll = np.deg2rad([pitch_deg, roll_deg])
        # Arm-chain pitch is q1+q2+q3; wrist roll minus base pan sets the jaw direction.
        posture = 0.04 * np.array([[0, 1, 1, 1, 0], [-1, 0, 0, 0, 1]])
        jac = np.zeros((3, w.model.nv))
        for _ in range(50):
            data.qpos[w.qadr[:5]] = q
            mujoco.mj_kinematics(w.model, data)
            mujoco.mj_comPos(w.model, data)
            error = np.r_[
                xyz - data.site_xpos[w.gripper_site], 0.04 * np.array([pitch, roll]) - posture @ q
            ]
            if np.linalg.norm(error) < 0.00008:
                break
            mujoco.mj_jacSite(w.model, data, jac, None, w.gripper_site)
            J = np.vstack([jac[:, w.dadr[:5]], posture])
            dq = J.T @ np.linalg.solve(J @ J.T + 0.00005 * np.eye(5), error)
            q = np.clip(q + np.clip(dq, -0.15, 0.15), *np.deg2rad(bounds))
        # The measured low-gain arm sags under gravity at a static pose. Compensate
        # in the demo's setpoint, not by changing an actuator or the robot's state.
        data.qpos[w.qadr[:5]] = q
        mujoco.mj_forward(w.model, data)
        kp = w.model.actuator_gainprm[w.actuators[:5], 0]
        return np.clip(np.rad2deg(q + data.qfrc_bias[w.dadr[:5]] / kp), *bounds)

    def send(self, delta, opening, phase):
        # The horizontal policy commands four arm joints; the controller links wrist roll.
        n = self.env.control_config.action_dim - 1
        action = np.r_[np.clip(delta[:n] / self.env.codec.max_delta_deg[:n], -1, 1), opening]
        self.done = self.step(action.astype(np.float32), phase)

    def move(self, xyz, pitch, opening, phase, reached, *, wait, stable=1):
        """Interpolate issued joint targets; a planned arrival is not a measured arrival."""
        arm = self.env.joint_controller
        start = arm.target_deg.copy()
        delta = self.joint_target(xyz, pitch, self.roll) - start
        # Peak velocity and acceleration of a cubic smoothstep are 1.5*d/T and 6*d/T².
        config = self.env.control_config
        travel = np.max(1.5 * np.abs(delta) / (0.75 * np.asarray(config.max_velocity_deg_s)))
        braking = np.max(
            np.sqrt(6 * np.abs(delta) / (0.85 * np.asarray(config.max_acceleration_deg_s2)))
        )
        ticks = max(8, int(np.ceil(max(travel, braking) * config.fps)))
        consecutive = 0
        for k in range(1, ticks + wait + 1):
            if self.done:
                break
            u = min(1.0, k / ticks)
            target = start + u**2 * (3 - 2 * u) * delta
            self.send(target - arm.target_deg, opening, phase)
            consecutive = consecutive + 1 if k >= ticks and reached() else 0
            if consecutive >= stable:
                return True
        return False

    def run(self, pitch, roll):
        """Return a failure reason or an empty string. All motion goes through env.step()."""
        e, w = self.env, self.world
        self.done, self.roll = False, roll
        self.close_at = self.close_end = 0
        # First descend clear of the cube. Only then bring the stationary pad up
        # beside the cube; the moving pad should not have to sweep it across the table.
        angle = np.deg2rad(roll)
        direction = np.array([np.cos(angle), np.sin(angle), 0.0])
        cube = w.cube_position
        approach = cube - 0.017 * direction
        hover = approach + [0, 0, 0.055]
        if not self.move(
            hover,
            pitch,
            OPEN,
            "pregrasp",
            lambda: (
                np.linalg.norm(w.gripper_position - hover) < 0.008
                and max(abs(w.joint_velocity())) < 8
            ),
            wait=26,
        ):
            return "pregrasp"

        low = approach + [0, 0, 0.005]
        if not self.move(
            low,
            pitch,
            OPEN,
            "descend",
            lambda: np.linalg.norm(w.gripper_position - low) < 0.009,
            wait=24,
        ):
            return "descent"

        def pad_gap():
            axis = w.data.xmat[w.gripper_body].reshape(3, 3)[:, 0].copy()
            axis[2] = 0
            axis /= np.linalg.norm(axis)
            half = w.object_extent_along(axis)
            tip = w.jaw_tips[0]
            return (cube - w.data.geom_xpos[tip]) @ axis - half - w.model.geom_size[tip, 0]

        def ready_to_close():
            # Use the same measured, pre-command capture window as the task. Also
            # wait for the arm *and its command* to settle so it cannot swing through.
            return (
                e.progress.phase == "pick"
                and e.progress.was_at_cube
                and 0.0006 <= pad_gap() <= 0.004
                and max(abs(w.joint_velocity())) < 5
                and max(abs(e.joint_controller.velocity_deg_s)) < 1e-4
            )

        target = low.copy()
        for _ in range(3):
            target += direction * np.clip(pad_gap() - 0.0025, -0.007, 0.010)
            if self.move(target, pitch, OPEN, "align", ready_to_close, wait=7, stable=2):
                break
        else:
            return "alignment"

        self.close_at = e.steps + 1  # one-based index of the first issued close command
        contact_ticks = 0
        for k in range(20):
            if self.done or e.progress.phase != "pick":
                return "lost_alignment_during_close"
            opening = max(HOLD, -0.08 * (k + 1))
            self.send(np.zeros(5), opening, "close")  # keep exactly the same five arm targets
            contact_ticks = contact_ticks + 1 if e.progress.pinched else 0
            if opening == HOLD and contact_ticks >= 3:
                break
        else:
            return "no_bilateral_pinch"
        self.close_end = e.steps

        if not self.move(
            w.gripper_position + [0, 0, 0.05],
            pitch,
            HOLD,
            "lift",
            lambda: e.progress.phase == "carry_place" and w.cube_position[2] > w.table_z + 0.050,
            wait=10,
        ):
            return "lift"
        goal = e.goal_xyz

        def tcp_for_cube(target):
            return target + (w.gripper_position - w.cube_position)

        if not self.move(
            tcp_for_cube(np.r_[goal[:2], w.table_z + 0.070]),
            90,
            HOLD,
            "transport",
            lambda: e.progress.carried and np.linalg.norm(w.cube_position[:2] - goal[:2]) < 0.013,
            wait=14,
        ):
            return "carry"
        if not self.move(
            tcp_for_cube(goal + [0, 0, 0.003]),
            90,
            HOLD,
            "place",
            lambda: w.cube_inside_frame and w.cube_position[2] < goal[2] + 0.013,
            wait=15,
        ):
            return "lower"

        if e.controlled is not None:
            # An open command isn't a release. Wait for first physical separation AND
            # table support in the frame, then keep the jaws open and lift straight up.
            while not self.done and not e.controlled.landing_tick:
                self.send(np.zeros(5), 1, "release")
            if not self.done:
                target = w.gripper_position + [0, 0, RELEASE_RETREAT_M]
                self.move(target, 90, 1, "retreat", lambda: True, wait=0)
            while not self.done:
                self.send(np.zeros(5), 1, "hold")
            return ""

        for _ in range(12):
            if self.done:
                return ""
            self.send(np.zeros(5), 1, "release")
        if not self.done:
            self.move(w.gripper_position + [0, 0, 0.04], 90, 1, "retreat", lambda: True, wait=0)
        while not self.done:
            self.send(np.zeros(5), 1, "hold")
        return ""
