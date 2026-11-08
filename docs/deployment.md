# Deployment invariants

The simulator and robot runtime must use the same:

1. observation ordering and units;
2. action ordering and units;
3. observation normalization and action scaling;
4. Cartesian action bounds and IK model;
5. camera-to-table coordinate convention;
6. 30 Hz control schedule.

A deployable policy artifact will include policy weights, normalization values, control limits,
camera calibration, FK geometry version, and the observation schema version. The GPU server trains
artifacts; it never participates in the robot's real-time loop.

The simulator sends clipped IK targets directly to its actuators. The robot runtime additionally
uses measured rate limits and an FK emergency check, which should almost never intervene. Hardware
rollouts should log those interventions; simulator rollouts should log raw actions, joint targets,
measured joints, cube estimates, and simulator-only truth.
