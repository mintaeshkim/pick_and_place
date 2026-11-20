"""Hardware-free startup tests using a simulated motor bus and virtual clock."""

from types import SimpleNamespace
import unittest

from homing import NAMES, hold_current_position, home, home_pair, release_leader_for_recording


class HomingTests(unittest.TestCase):
    def test_seed_goal_before_enabling_torque(self):
        events = []
        raw = {n: 2048 for n in NAMES}
        bus = SimpleNamespace(
            sync_read=lambda *a, **kw: dict(raw),
            sync_write=lambda register, target, **kw: events.append((register, target, kw)),
            enable_torque=lambda **kw: events.append(("enable", kw)),
        )
        hold_current_position(bus)
        self.assertEqual(events, [("Goal_Position", raw, {"normalize": False}), ("enable", {"num_retry": 2})])

    def make_system(self, follow=True):
        q = dict.fromkeys(NAMES, 0.0)
        commands = []
        bus = SimpleNamespace(is_calibrated=True,
            calibration={n: SimpleNamespace(range_min=0, range_max=4095) for n in NAMES},
            motors={n: SimpleNamespace(model="sts3215") for n in NAMES},
            model_resolution_table={"sts3215": 4096},
            sync_read=lambda *a, **kw: dict(q))

        def send(action):
            commands.append(dict(action))
            if follow:
                q.update({n: action[n + ".pos"] for n in NAMES})
            return action

        clock = [0.0]
        cfg = {"home_pose_verified": True, "fps": 10, "home_speed_deg_s": 5,
               "home_gripper_speed_per_s": 10, "home_tracking_error_deg": 1}
        return SimpleNamespace(bus=bus, send_action=send), cfg, commands, clock

    def test_rate_limits_and_arrival(self):
        robot, cfg, commands, clock = self.make_system()
        target = [2, -2, 1, 0, 0, 5]
        def sleep(dt):
            clock[0] += dt
        home(robot, target, cfg, clock=lambda: clock[0], sleep=sleep)
        previous = dict.fromkeys((n + ".pos" for n in NAMES), 0.0)
        for action in commands:
            for i, name in enumerate(NAMES):
                self.assertLessEqual(abs(action[name + ".pos"] - previous[name + ".pos"]),
                                     (0.5 if i < 5 else 1.0) + 1e-9)
            previous = action
        self.assertEqual([commands[-1][n + ".pos"] for n in NAMES], target)

    def test_stalled_arm_aborts(self):
        robot, cfg, commands, clock = self.make_system(follow=False)
        with self.assertRaisesRegex(RuntimeError, "tracking error"):
            home(robot, [20, 0, 0, 0, 0, 0], cfg, clock=lambda: clock[0],
                 sleep=lambda dt: clock.__setitem__(0, clock[0] + dt))
        self.assertLess(len(commands), 10)

    def test_cancel_and_limits_send_no_commands(self):
        robot, cfg, commands, clock = self.make_system()
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            home(robot, [0]*6, cfg, cancelled=lambda: True)
        with self.assertRaisesRegex(ValueError, "calibrated limits"):
            home(robot, [181, 0, 0, 0, 0, 0], cfg)
        self.assertFalse(commands)

    def test_unverified_pose_sends_no_commands(self):
        robot, cfg, commands, clock = self.make_system()
        cfg["home_pose_verified"] = False
        with self.assertRaisesRegex(ValueError, "physical correspondence"):
            home(robot, [0]*6, cfg)
        self.assertFalse(commands)


class DualHomeTests(unittest.TestCase):
    def pair(self, slow_leader=False):
        events = []
        def arm(role):
            q = dict.fromkeys(NAMES, 0.0)
            bus = SimpleNamespace(is_calibrated=True,
                calibration={n: SimpleNamespace(range_min=0, range_max=4095) for n in NAMES},
                motors={n: SimpleNamespace(model="sts3215") for n in NAMES},
                model_resolution_table={"sts3215": 4096})
            bus.commands = []
            bus.positions = q
            bus.desired = dict(q)
            bus.sync_read = lambda register, **kw: dict.fromkeys(NAMES, 0) if register == "Operating_Mode" else dict(q)
            def write(register, values, **kw):
                events.append((role, "target"))
                if kw.get("normalize") is not False:
                    bus.commands.append(dict(values))
                    bus.desired.update(values)
                if not (slow_leader and role == "leader") or kw.get("normalize") is False:
                    q.update(values)
            bus.sync_write = write
            bus.enable_torque = lambda **kw: events.append((role, "enabled"))
            bus.disable_torque = lambda: events.append((role, "released"))
            return SimpleNamespace(bus=bus)
        return arm("follower"), arm("leader"), events

    def test_both_home_then_only_leader_is_released(self):
        follower, leader, events = self.pair()
        cfg = {"home_both_on_start": True, "start_pose": [1, -1, 1, 0, 1, 3],
               "fps": 10, "start_joint_tolerance_deg": 3, "start_gripper_tolerance": 5}
        clock = [0.0]
        sleep = lambda dt: clock.__setitem__(0, clock[0] + dt)
        report = home_pair(follower, leader, cfg, clock=lambda: clock[0], sleep=sleep)
        for role in ("leader", "follower"):
            self.assertEqual([report["final"][role][n] for n in NAMES], cfg["start_pose"])
        self.assertNotIn(("leader", "released"), events)
        release_leader_for_recording(leader, sleep=sleep)
        self.assertEqual(events[-1], ("leader", "released"))
        self.assertNotIn(("follower", "released"), events)
        self.assertFalse(cfg.get("home_pose_verified", False))

    def test_mismatched_leader_calibration_prevents_motion(self):
        follower, leader, events = self.pair()
        leader.bus.is_calibrated = False
        with self.assertRaisesRegex(ValueError, "calibration"):
            home_pair(follower, leader, {"home_both_on_start": True, "start_pose": [0]*6})
        self.assertFalse(events)

    def test_concurrent_commands_keep_rate_limits(self):
        follower, leader, events = self.pair()
        cfg = {"home_both_on_start": True, "start_pose": [4, -3, 2, 0, 4, 10],
               "fps": 10, "home_speed_deg_s": 5, "home_gripper_speed_per_s": 10,
               "start_joint_tolerance_deg": 3, "start_gripper_tolerance": 5}
        clock = [0.0]
        report = home_pair(follower, leader, cfg, clock=lambda: clock[0],
                           sleep=lambda dt: clock.__setitem__(0, clock[0] + dt))
        after_enable = events[events.index(("leader", "enabled")) + 1:]
        roles = [role for role, event in after_enable if event == "target"]
        self.assertEqual(roles, ["follower", "leader"] * len(follower.bus.commands))
        self.assertTrue(report["concurrent"])
        self.assertEqual(report["arm_speed_deg_s"], 5)
        self.assertLess(clock[0], 2)
        for arm in (follower, leader):
            previous = dict.fromkeys(NAMES, 0.0)
            for command in arm.bus.commands:
                for i, n in enumerate(NAMES):
                    self.assertLessEqual(abs(command[n] - previous[n]), (0.5 if i < 5 else 1) + 1e-9)
                previous = command

    def test_cancelled_countdown_does_not_release_leader(self):
        follower, leader, events = self.pair()
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            release_leader_for_recording(leader, cancelled=lambda: True, sleep=lambda dt: None)
        self.assertFalse(events)

    def test_slow_moving_leader_catches_up_without_widening_error_limit(self):
        follower, leader, events = self.pair(slow_leader=True)
        cfg = {"home_both_on_start": True, "start_pose": [10, 0, 0, 0, 0, 0],
               "fps": 10, "home_speed_deg_s": 5, "start_joint_tolerance_deg": 3,
               "start_gripper_tolerance": 5}
        clock = [0.0]
        def sleep(dt):
            clock[0] += dt
            for n in NAMES:
                delta = leader.bus.desired[n] - leader.bus.positions[n]
                leader.bus.positions[n] += max(-2 * dt, min(2 * dt, delta))
        report = home_pair(follower, leader, cfg, clock=lambda: clock[0], sleep=sleep)
        self.assertGreater(report["catchup_pauses"], 0)
        self.assertLessEqual(abs(report["final"]["leader"]["shoulder_pan"] - 10),
                             cfg["start_joint_tolerance_deg"])
        self.assertLess(clock[0], 30)

    def test_stalled_leader_holds_targets_then_aborts(self):
        follower, leader, events = self.pair(slow_leader=True)
        cfg = {"home_both_on_start": True, "start_pose": [10, 0, 0, 0, 0, 0],
               "fps": 10, "start_joint_tolerance_deg": 3, "start_gripper_tolerance": 5}
        clock = [0.0]
        with self.assertRaisesRegex(RuntimeError, "did not catch up"):
            home_pair(follower, leader, cfg, clock=lambda: clock[0],
                      sleep=lambda dt: clock.__setitem__(0, clock[0] + dt))
        self.assertLessEqual(max(c["shoulder_pan"] for c in leader.bus.commands), 4.5)

    def test_two_degree_residual_reaches_home_at_faster_speed(self):
        follower, leader, events = self.pair(slow_leader=True)
        cfg = {"home_both_on_start": True, "start_pose": [20, 0, 0, 0, 0, 0],
               "fps": 30, "home_speed_deg_s": 10, "start_joint_tolerance_deg": 3,
               "start_gripper_tolerance": 5}
        clock = [0.0]
        def sleep(dt):
            clock[0] += dt
            for n in NAMES:
                delta = leader.bus.desired[n] - leader.bus.positions[n]
                # Loaded servo moves at 6 deg/s but retains a 2-degree offset.
                step = max(0, abs(delta) - 2)
                leader.bus.positions[n] += max(-6 * dt, min(6 * dt,
                    step if delta > 0 else -step))
        report = home_pair(follower, leader, cfg, clock=lambda: clock[0], sleep=sleep)
        self.assertGreater(report["catchup_pauses"], 0)
        self.assertLessEqual(abs(report["final"]["leader"]["shoulder_pan"] - 20), 3)
        self.assertLess(clock[0], 30)
        for arm in (follower, leader):
            previous = 0
            for command in arm.bus.commands:
                self.assertLessEqual(abs(command["shoulder_pan"] - previous), 10 / 30 + 1e-9)
                previous = command["shoulder_pan"]

    def test_sudden_large_error_still_trips_five_degree_guard(self):
        follower, leader, events = self.pair()
        original_read = leader.bus.sync_read
        def read(register, **kwargs):
            values = original_read(register, **kwargs)
            if register == "Present_Position" and leader.bus.commands:
                values["shoulder_pan"] += 20
            return values
        leader.bus.sync_read = read
        cfg = {"home_both_on_start": True, "start_pose": [10, 0, 0, 0, 0, 0],
               "fps": 10, "start_joint_tolerance_deg": 3, "start_gripper_tolerance": 5}
        clock = [0.0]
        with self.assertRaisesRegex(RuntimeError, "exceeded 5 degrees"):
            home_pair(follower, leader, cfg, clock=lambda: clock[0],
                      sleep=lambda dt: clock.__setitem__(0, clock[0] + dt))


if __name__ == "__main__":
    unittest.main()
