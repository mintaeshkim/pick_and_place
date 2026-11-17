"""Offline checks for the separate post-homing recording workflow."""

import json
from types import SimpleNamespace
import unittest

from collect import HERE, JOINTS, load_config
from collect_after_home import make_config, wait_for_leader


class AfterHomeTests(unittest.TestCase):
    def test_sample_config_does_not_change_normal_recorder(self):
        path = HERE / "collection_config.json"
        before = path.read_text()
        cfg = make_config(SimpleNamespace(config=path, record=True, sample=True,
                                         output=None, home_speed_deg_s=5))
        self.assertTrue(cfg["auto_home_on_start"])
        self.assertTrue(cfg["home_authorized"])
        self.assertTrue(cfg["wait_for_leader_after_home"])
        self.assertFalse(cfg["home_both_on_start"])
        self.assertEqual(cfg["collection_limit"], 1)
        self.assertEqual(cfg["start_pose"], json.loads(before)["start_pose"])
        self.assertIn("sample_homed_", cfg["dataset_root"])
        self.assertEqual(before, path.read_text())
        self.assertFalse(load_config(path)["auto_home_on_start"])

    def test_handoff_waits_for_alignment_and_stability_without_sending(self):
        clock = [0.0]
        target = [0, -43, 38, 55, 0, 30]
        robot = SimpleNamespace(bus=SimpleNamespace(sync_read=lambda *a, **kw: dict(zip(JOINTS, target))))
        def leader_action():
            pose = list(target)
            if clock[0] < 1:
                pose[4] = 50
            return {n + ".pos": v for n, v in zip(JOINTS, pose)}
        leader = SimpleNamespace(get_action=leader_action)
        cfg = {"fps": 20, "start_joint_tolerance_deg": 3, "start_gripper_tolerance": 5}
        wait_for_leader(robot, leader, target, cfg, clock=lambda: clock[0],
                        sleep=lambda dt: clock.__setitem__(0, clock[0] + dt))
        self.assertGreaterEqual(clock[0], 1.5)
        self.assertLess(clock[0], 1.7)

    def test_cancelled_handoff_does_not_read_or_actuate(self):
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            wait_for_leader(SimpleNamespace(), SimpleNamespace(), [0]*6, {}, cancelled=lambda: True)


if __name__ == "__main__":
    unittest.main()
