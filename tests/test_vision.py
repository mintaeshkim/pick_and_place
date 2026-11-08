import numpy as np

from pick_and_place.so101.vision import CameraCalibration, ColorCubeEstimator


def test_rgb_estimator_recovers_synthetic_cube_center() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[45:55, 45:55] = [255, 0, 0]
    calibration = CameraCalibration(
        np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]], dtype=float),
        np.eye(4),
    )

    estimate = ColorCubeEstimator().estimate(image, calibration)

    assert estimate.detected
    np.testing.assert_allclose(estimate.position_m, [0, 0, 0.3], atol=0.02)
