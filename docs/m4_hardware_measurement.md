# M4 hardware measurement

M4 produces two versioned artifacts:

- `camera.json`: intrinsics, distortion, image resolution, and camera-to-table transform;
- `hardware.json`: measured joint/gripper latency, speed, acceleration, and settling metrics.

Raw outputs should stay under `runs/`, which is ignored by Git. Review the resulting JSON before
copying any selected artifact into a deployment configuration.

## 1. Camera calibration

Use a rigid checkerboard with 8 × 6 **inner corners** and measure the printed square size. Keep the
camera fixed after calibration.

Capture at least 15 images with the checkerboard at different positions, depths, and tilts:

```bash
python scripts/capture_checkerboard.py \
  --camera 0 \
  --output runs/camera/intrinsics \
  --count 15
```

Then place the checkerboard flat on the table. Capture one more image into a separate directory.
The board origin is the first detected inner corner, and board yaw is the table-frame direction of
the detected checkerboard `+x` row. Measure that origin from the robot mount before solving:

```bash
python scripts/capture_checkerboard.py \
  --camera 0 \
  --output runs/camera/table \
  --count 1

python scripts/calibrate_camera.py \
  --intrinsics-dir runs/camera/intrinsics \
  --table-image runs/camera/table/checkerboard_000.png \
  --output runs/camera/camera.json \
  --square-size-m 0.020 \
  --board-origin-x-m 0.140 \
  --board-origin-y-m -0.080 \
  --board-yaw-deg 0
```

Reprojection error checks only image geometry. Validate the full table transform by placing the cube
center at measured points:

```bash
python scripts/measure_camera_accuracy.py \
  --camera 0 \
  --calibration runs/camera/camera.json \
  --points configs/camera_validation_points.csv \
  --output runs/camera/accuracy.json
```

The initial deployment gate is p95 table-position error below 5 mm. If it fails, fix camera mounting,
board measurement, focus, or calibration before compensating in the policy.

## 2. SO-101 response measurement

Install the optional LeRobot/Feetech dependencies and complete the standard LeRobot SO-101 motor
calibration first:

```bash
python -m pip install -e '.[hardware]'
```

Secure the robot base, clear the complete swept workspace, keep power cutoff within reach, and start
with a folded pose safely above the table. LeRobot disables motor torque when it disconnects by
default, so support the arm before ending the process. First inspect the dry-run plan; this does not
connect to or move the robot:

```bash
python scripts/measure_servo_response.py \
  --port /dev/tty.usbmodemXXXXXXXX \
  --robot-id so101_pick_place \
  --output runs/hardware/hardware.json
```

Only after checking the plan, enable the small ±3° and gripper step responses:

```bash
python scripts/measure_servo_response.py \
  --port /dev/tty.usbmodemXXXXXXXX \
  --robot-id so101_pick_place \
  --output runs/hardware/hardware.json \
  --execute
```

The script checks joint limits and interpolated FK table/workspace clearance before every command. It
records raw samples to CSV and returns each joint to its starting position after a trial.

## 3. Apply measurements to simulation

```python
from so101_pick_place import PickAndPlaceEnv
from so101_pick_place.measurements import HardwareProfile

profile = HardwareProfile.load("runs/hardware/hardware.json")
env = PickAndPlaceEnv(control=profile.control_config())
```

The generated control configuration uses 80% of measured peak velocity, 50% of measured peak
acceleration, and measured onset latency. These are conservative starting values, not final certified
hardware limits.
