"""Offline verification of replacement-servo setup scope."""

from types import SimpleNamespace
import unittest

from configure_wrist_motor import configure


class ConfigureWristTests(unittest.TestCase):
    def test_only_single_servo_setup_and_readback(self):
        calls = []
        def read(register, motor, **kwargs):
            calls.append(("read", register, motor))
            return {"ID": 5, "Torque_Enable": 0}[register]
        bus = SimpleNamespace(default_baudrate=1000000,
            set_baudrate=lambda value: None, broadcast_ping=lambda: {1: 777},
            setup_motor=lambda motor: calls.append(("setup", motor)), read=read)
        report = configure(bus)
        self.assertEqual(calls, [("setup", "wrist_roll"), ("read", "ID", "wrist_roll"),
                                 ("read", "Torque_Enable", "wrist_roll")])
        self.assertEqual(report, {"id": 5, "baudrate": 1000000, "torque_enabled": 0})

    def test_failed_readback_is_not_reported_as_success(self):
        bus = SimpleNamespace(default_baudrate=1000000, set_baudrate=lambda value: None,
                              broadcast_ping=lambda: {5: 777}, setup_motor=lambda motor: None,
                              read=lambda register, motor, **kwargs: 1)
        with self.assertRaisesRegex(RuntimeError, "Verification failed"):
            configure(bus)

    def test_connected_chain_is_rejected_before_register_writes(self):
        bus = SimpleNamespace(default_baudrate=1000000, set_baudrate=lambda value: None,
                              broadcast_ping=lambda: {1: 777, 2: 777, 5: 777})
        with self.assertRaisesRegex(RuntimeError, "Multiple motor IDs"):
            configure(bus)

    def test_restore_isolated_shoulder_to_id_two(self):
        calls = []
        bus = SimpleNamespace(default_baudrate=1000000, set_baudrate=lambda value: None,
            broadcast_ping=lambda: {5: 777}, setup_motor=lambda motor: calls.append(motor),
            read=lambda register, motor, **kwargs: {"ID": 2, "Torque_Enable": 0}[register])
        result = configure(bus, "shoulder_lift")
        self.assertEqual(calls, ["shoulder_lift"])
        self.assertEqual(result["id"], 2)


if __name__ == "__main__":
    unittest.main()
