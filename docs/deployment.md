# Deployment invariants

The simulator and robot runtime must use the same:

1. observation ordering and units;
2. action ordering and units;
3. observation normalization and action scaling;
4. joint limiter and FK path checker;
5. camera-to-table coordinate convention;
6. 30 Hz control schedule.

A deployable policy artifact will include policy weights, normalization values, control limits,
camera calibration, FK geometry version, and the observation schema version. The GPU server trains
artifacts; it never participates in the robot's real-time loop.

Each rollout should log the raw policy action, limited command, measured joints, cube estimate,
safety intervention, and simulator-only truth when available. This separates calibration failures
from controller, contact-model, and policy failures.
