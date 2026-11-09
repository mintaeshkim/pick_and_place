import numpy as np

from so101.config import ServoConfig
from so101.servo import PositionServo


def test_servo_reference_obeys_velocity_and_acceleration_limits() -> None:
    config = ServoConfig()
    dt = 0.005
    servo = PositionServo(config, dt)
    servo.reset(np.zeros(6))
    servo.set_goal(np.ones(6))
    positions = []
    velocities = []

    for _ in range(400):
        servo.step(servo.reference_position, servo.reference_velocity)
        positions.append(servo.reference_position.copy())
        velocities.append(servo.reference_velocity.copy())

    velocity = np.asarray(velocities)
    acceleration = np.diff(velocity, axis=0) / dt
    assert np.all(np.abs(velocity) <= np.deg2rad(config.max_velocity_deg_s) + 1e-9)
    assert np.all(np.abs(acceleration) <= np.deg2rad(config.max_acceleration_deg_s2) + 1e-9)
    np.testing.assert_allclose(positions[-1], np.ones(6), atol=1e-5)


def test_servo_torque_is_bounded() -> None:
    config = ServoConfig()
    servo = PositionServo(config, 0.005)
    servo.reset(np.zeros(6))
    servo.set_goal(np.ones(6))

    torque = servo.step(-np.ones(6), -10.0 * np.ones(6))

    assert np.all(np.abs(torque) <= np.asarray(config.max_torque_nm))
