import numpy as np
import pytest

from pick_and_place.so101.contracts import CartesianAction, CubeEstimate, JointAction, Observation


def test_observation_vector_has_stable_order_and_size() -> None:
    observation = Observation(
        CubeEstimate([0.2, 0.1, 0.015], True, 0.8),
        [1, 2, 3, 4, 5],
        [6, 7, 8, 9, 10],
        25,
        [0.21, 0.09, 0.08],
        [0.25, -0.05, 0.1],
        1.0,
    )

    assert observation.as_vector().shape == (Observation.SIZE,)
    np.testing.assert_allclose(observation.as_vector()[:5], [0.2, 0.1, 0.015, 1, 0.8])


def test_actions_reject_wrong_shapes() -> None:
    with pytest.raises(ValueError):
        CartesianAction.from_array([0, 0, 50])
    with pytest.raises(ValueError):
        JointAction.from_array([0, 0, 0, 0, 50])
