"""Offline verification of the bounded wrist test; never connects to hardware."""

from types import SimpleNamespace
import unittest

from test_wrist_motion import wrist_step


class WristStepTests(unittest.TestCase):
    def system(self, follow=True):
        state = {"q": 84.5, "writes": [], "torque": [], "raw_goal_seeded": False}
        def read(register, joint, **kw):
            if register == "Operating_Mode":
                return 0
            return 3009 if kw.get("normalize") is False else state["q"]
        def write(register, joint, value, **kw):
            state["writes"].append((register, joint, value, kw))
            if kw.get("normalize") is False:
                state["raw_goal_seeded"] = True
            elif follow:
                state["q"] = value
        def enable(joint):
            self.assertTrue(state["raw_goal_seeded"])
            state["torque"].append((joint, True))
        bus = SimpleNamespace(is_calibrated=True, sync_read=lambda *a, **kw: {"wrist_roll": 0},
            read=read, write=write, enable_torque=enable,
            disable_torque=lambda joint: state["torque"].append((joint, False)),
            calibration={"wrist_roll": SimpleNamespace(range_min=0, range_max=4095)},
            motors={"wrist_roll": SimpleNamespace(model="sts3215")},
            model_resolution_table={"sts3215": 4096})
        return bus, state

    def test_preview_does_not_write(self):
        bus, state = self.system()
        report = wrist_step(bus, 0)
        self.assertEqual(report["step_deg"], -3)
        self.assertFalse(state["writes"])
        self.assertFalse(state["torque"])

    def test_step_is_limited_and_restores_torque_off(self):
        bus, state = self.system()
        clock = [0.0]
        report = wrist_step(bus, 0, True, clock=lambda: clock[0],
                            sleep=lambda dt: clock.__setitem__(0, clock[0] + dt))
        self.assertEqual(state["torque"], [("wrist_roll", True), ("wrist_roll", False)])
        self.assertLessEqual(abs(report["final_deg"] - 81.5), 0.5)
        self.assertTrue(all(w[1] == "wrist_roll" for w in state["writes"]))
        values = [w[2] for w in state["writes"] if not w[3]]
        self.assertTrue(all(abs(b-a) <= 0.050001 for a,b in zip([84.5]+values,values)))

    def test_stall_and_cancel_disable_only_wrist(self):
        for cancel in (True, False):
            bus, state = self.system(follow=False)
            clock = [0.0]
            with self.assertRaises(RuntimeError):
                wrist_step(bus, 0, True, cancelled=lambda: cancel, clock=lambda: clock[0],
                           sleep=lambda dt: clock.__setitem__(0, clock[0] + dt))
            self.assertEqual(state["torque"][-1], ("wrist_roll", False))


if __name__ == "__main__":
    unittest.main()
