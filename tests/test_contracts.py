import numpy as np
import pytest

from envs.so101_state.contracts import JointAction


def test_joint_action_vector_round_trip() -> None:
    values = np.array([0.5, -0.4, 0.3, 0.2, 0.1, 60], dtype=np.float32)
    np.testing.assert_array_equal(JointAction.from_array(values).as_vector(), values)
    with pytest.raises(ValueError):
        JointAction.from_array([0, 0, 0, 0, 50])
