"""Verify Feetech offset direction and register limits without hardware."""

import unittest
from align_wrist_calibration import calculate_offset


class WristAlignmentTests(unittest.TestCase):
    def test_measured_residual_moves_reference_in_correct_direction(self):
        self.assertEqual(calculate_offset(-1291, 203, 63), -1151)
        self.assertEqual(203 - (-1151 - -1291), 63)

    def test_opposite_residual_and_no_change(self):
        self.assertEqual(calculate_offset(100, 63, 203), -40)
        self.assertEqual(calculate_offset(100, 203, 203), 100)

    def test_large_or_out_of_register_changes_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "30 degrees"):
            calculate_offset(0, 2048, 1024)
        with self.assertRaisesRegex(ValueError, "register range"):
            calculate_offset(2040, 203, 63)


if __name__ == "__main__":
    unittest.main()
