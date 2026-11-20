"""Hardware-free tests for per-attempt dual homing and Enter handoff."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import collect_homed


class HomedRecordingTests(unittest.TestCase):
    def fixture(self):
        cfg = {"start_pose": [0, -43, 38, 55, 0, 30], "fps": 30,
               "start_joint_tolerance_deg": 3, "start_gripper_tolerance": 5}
        events = []
        def arm(role):
            bus = SimpleNamespace(
                sync_read=lambda *a, **kw: dict(zip(collect_homed.JOINTS, cfg["start_pose"])),
                disable_torque=lambda: events.append(role + "_released"))
            return SimpleNamespace(bus=bus)
        def home(robot, leader, trial, **kwargs):
            self.assertTrue(trial["home_both_on_start"])
            events.append("home")
            return {"target": cfg["start_pose"], "concurrent": True}
        def sample(robot, leader):
            self.assertEqual(events[-1], "leader_released")
            events.append("sample")
            return {"state": list(cfg["start_pose"])}
        return cfg, events, arm("follower"), arm("leader"), home, sample

    def test_enter_during_homing_does_not_release_leader(self):
        cfg, events, robot, leader, home, sample = self.fixture()
        keys = iter([None, "\r", None, None, "\r"])
        with tempfile.TemporaryDirectory() as tmp:
            result = collect_homed.prepare_episode(robot, leader, cfg, Path(tmp), 0, 1,
                key_fn=lambda: next(keys), home_fn=home, sample_fn=sample, sleep_fn=lambda dt: None)
            self.assertEqual(events, ["home", "leader_released", "sample"])
            self.assertEqual(result["state"], cfg["start_pose"])
            report = json.loads((Path(tmp)/"homing/episode_000000_attempt_001.json").read_text())
            self.assertEqual(report["result"], "handed_over")

    def test_cancel_during_preparation_never_releases_or_captures(self):
        cfg, events, robot, leader, home, sample = self.fixture()
        keys = iter([None, None, "q"])
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "cancelled"):
                collect_homed.prepare_episode(robot, leader, cfg, Path(tmp), 0, 1,
                    key_fn=lambda: next(keys), home_fn=home, sample_fn=sample, sleep_fn=lambda dt: None)
        self.assertEqual(events, ["home"])

    def test_homing_failure_prevents_handoff_and_is_logged(self):
        cfg, events, robot, leader, home, sample = self.fixture()
        def failed_home(*a, **kw):
            raise RuntimeError("tracking error")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "tracking error"):
                collect_homed.prepare_episode(robot, leader, cfg, Path(tmp), 0, 1,
                    key_fn=lambda: None, home_fn=failed_home, sample_fn=sample)
            report=json.loads((Path(tmp)/"homing/episode_000000_attempt_001.json").read_text())
            self.assertEqual(report["result"], "stopped")
        self.assertEqual(events, [])

    def test_each_retry_homes_again(self):
        cfg, events, robot, leader, home, sample = self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            for attempt in (1,2):
                keys=iter([None,None,"\r"])
                collect_homed.prepare_episode(robot, leader, cfg, Path(tmp), 0, attempt,
                    key_fn=lambda: next(keys), home_fn=home, sample_fn=sample, sleep_fn=lambda dt: None)
            self.assertEqual(len(list((Path(tmp)/"homing").glob("*.json"))),2)
        self.assertEqual(events, ["home", "leader_released", "sample"]*2)

    def test_pose_drift_while_holding_prevents_release(self):
        cfg, events, robot, leader, home, sample = self.fixture()
        robot.bus.sync_read=lambda *a, **kw: dict.fromkeys(collect_homed.JOINTS, 100)
        keys=iter([None,None,"\r"])
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "left HOME"):
                collect_homed.prepare_episode(robot, leader, cfg, Path(tmp), 0, 1,
                    key_fn=lambda: next(keys), home_fn=home, sample_fn=sample)
        self.assertEqual(events,["home"])

    def test_default_configuration_is_separate_and_faster(self):
        path=collect_homed.HERE/"collection_config.json";before=path.read_text()
        args=SimpleNamespace(config=path,record=False,sample=False,resume=False,
                             output=None,home_speed_deg_s=30,home_gripper_speed=40)
        cfg=collect_homed.build_config(args)
        self.assertEqual(cfg["home_speed_deg_s"],30)
        self.assertEqual(cfg["home_gripper_speed_per_s"],40)
        self.assertEqual(cfg["start_pose_policy"],"homed")
        self.assertTrue(cfg["home_before_each_attempt"])
        self.assertEqual(path.read_text(),before)

    def test_fast_dual_trajectory_still_limits_each_command(self):
        import test_homing
        follower,leader,events=test_homing.DualHomeTests().pair()
        from homing import home_pair
        cfg={"home_both_on_start":True,"start_pose":[30,-20,10,5,20,30],
             "fps":30,"home_speed_deg_s":30,"home_gripper_speed_per_s":40,
             "start_joint_tolerance_deg":3,"start_gripper_tolerance":5}
        clock=[0.0]
        report=home_pair(follower,leader,cfg,clock=lambda:clock[0],
                        sleep=lambda dt:clock.__setitem__(0,clock[0]+dt))
        self.assertTrue(report["concurrent"])
        self.assertLess(clock[0],1.5)
        for arm in (follower,leader):
            previous=dict.fromkeys(collect_homed.JOINTS,0.0)
            for command in arm.bus.commands:
                for i,n in enumerate(collect_homed.JOINTS):
                    self.assertLessEqual(abs(command[n]-previous[n]),(1 if i<5 else 40/30)+1e-9)
                previous=command


if __name__=="__main__":
    unittest.main()
