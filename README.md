# SO-101 Pick and Place

Goal-conditioned RLPD with future-goal HER for SO-101 manipulation. The current experiment
starts online RL from scratch with 50 successful demonstrations, state observations, direct
joint deltas, and native MuJoCo position actuators. Fetch is retained as the SAC algorithm check.

## Control path

```text
37-D observation + 3-D goal
-> actor -> five joint deltas + absolute gripper opening
-> q_cmd = clip(q_measured + delta_q, joint_min, joint_max)
-> command latency -> native MuJoCo position actuators
```

`SO101GoalEnv` runs at 25 Hz for 250 steps (10 seconds). Each normalized arm action maps to a
target offset of at most 0.1 rad (5.73 degrees) from the measured angle. The sixth action sets
absolute gripper opening in [0, 100]. Target offsets do not impose a physical velocity limit.
There is no IK, FK shield, rate filter, or custom servo in the policy execution path. The native
position actuators use kp=250, kv=5, and a 2.94 Nm force limit. Only the native PD gains are
tuned: commands are held for each control interval, without interpolation or another motion
profile. These are simulation gains, not identified hardware parameters.

The model retains one command-cycle of arm latency and two cycles of gripper latency. The first
25 observation values contain gripper xyz, cube xyz, their relative position and finite-difference
velocity, measured joints and joint velocities, measured gripper opening, and cube detection state.
The last 12 values contain the two most recently issued absolute commands, newest first: five
joint targets in degrees and one gripper target in [0, 100] per command. Reset pads both entries
with the initial holding command. These are issued targets before transport latency, not simulator
feedback or future actions; they can be logged identically on hardware. No command filter or
dynamics randomization is added.

The RLPD entry point now uses a **25 mm goal radius** and an issued-command change cost:

```text
reward = (-1 if goal_distance > 0.025 else 0)
         - 0.05 * sum(((issued_target - previous_issued_target) / scale)**2)
scale  = [5.73 deg per arm joint, 50 gripper-opening units]
```

The exact arm scales come from the existing 0.1 rad action bounds. The cost uses the actual
issued absolute targets, including joint-position clipping, before transport latency. Constant
targets cost zero. Both online and demo replay retain this goal-independent cost when HER
relabels goals; only the sparse position term is recomputed. Success itself remains a position
test, independent of the cost. Half the goals are on the table and half are airborne, with full
resets. Vision can replace the cube estimate later without changing observation or action shapes.
Older policies retain their saved goal radius and reward settings during evaluation.

Use `--command-relative` when collecting demonstrations or starting a new RLPD run with
bounded targets. The arm delta is added to the previous issued target, with command velocity
limits of 60°/s (90°/s for wrist roll) and acceleration limits of 180°/s² (270°/s² for wrist
roll). The controller reserves braking distance before joint position limits. The same
`JointTargetController` runs in MuJoCo and in `LeRobotSO101.send_joint_action`: initialize it
with the first measured arm angles and use the returned issued command for observation history.
Exported policies record the command rule. Training checks that demonstrations and resumed
checkpoints use the selected rule.

The earlier Cartesian controller and `SO101FetchParityEnv` remain available for old diagnostics.

## Repository

```text
agent/              SAC, RLPD, goal normalization, replay, and shared training
fetch/              official Fetch environment adapter
so101/              Fetch-parity and deployment-oriented SO-101 environments
scripts/             executable training, evaluation, and calibration entry points
configs/             fixed SO-101 evaluation tasks and camera validation points
tests/               unit and end-to-end smoke tests
```

`fetch/` and `so101/` do not import each other. Their parity runs use the same code in `agent/`,
so the same agent can be used with each environment's observation and action contract.

## Setup

Miniconda or Miniforge is required. The single development environment is named `so101`.

```bash
conda env create --solver libmamba -f environment.yml
conda activate so101
pytest -q
python scripts/smoke_sim.py
```

Update an existing environment with:

```bash
conda env update --solver libmamba -n so101 -f environment.yml --prune
```

On a headless Linux machine, prefix MuJoCo commands with `MUJOCO_GL=egl`.

## Training

The current GC-RLPD+HER run uses the existing 50 verified demonstrations (25 table goals,
25 air goals). Actor and critics start randomly; there is no BC or offline critic pretraining.
Upgrade the existing 50 demos without changing their actions, goals, or measured trajectories:

```bash
python scripts/add_command_history.py \
  --input data/so101_sim_demos_native_pd_50.npz \
  --output data/so101_sim_demos_native_pd_history_50.npz --verify-replay
```

To collect new demos with command history and start a 50k experiment:

```bash
MUJOCO_GL=egl python scripts/collect_sim_demos.py \
  --output data/so101_sim_demos_native_pd_history_50.npz \
  --episodes 50

MUJOCO_GL=egl python scripts/train_so101_rlpd.py \
  --run-dir runs/so101-rlpd-her-smooth25-seed0-50k \
  --demos data/so101_sim_demos_native_pd_history_50.npz \
  --steps 50000 \
  --success-radius 0.025 --command-change-weight 0.05 \
  --seed 0
```

Every critic minibatch contains 128 demo and 128 online transitions. Both buffers apply
future-goal HER with `k=4`. Ten independent LayerNorm critics learn with 20 critic updates per
online step, then one actor and temperature update. Targets use the minimum of two randomly
selected target critics; the actor uses the ensemble mean. Critics are batched for GPU training.
This follows [RLPD](https://github.com/ikostrikov/rlpd) with goal conditioning and HER added.
The same 50 demo trajectories are reused: command costs are reconstructed from their stored
command-history observations, and replay recomputes their position rewards at the new radius.
Changing the radius or command-cost weight requires a fresh run; `--resume` checks both values.
The GC adaptation retains the previous actor, discount 0.98, initial temperature 0.2, target
entropy -6, and entropy term in the critic backup.

The first 5,000 simulation steps fill online replay with random actions, without gradient
updates. Subsequently, updates run during each rollout using completed online episodes for
HER future goals. Every episode starts from a full reset. Checkpoints and evaluations are
saved every 5k steps, with 100 fixed evaluation seeds. `progress.csv` records Q, target Q,
temperature, exact update counts, the goal-independent reward offset, and contact-confirmed lift. A lift requires cube center
height ≥60 mm with gripper contact for at least five steps (0.2 seconds). Goal-position success
is reported separately in `evaluation.csv`. Checkpoints retain replay and sampling RNG states.

The demonstrator uses the acceleration-continuous IK revision only as an offline data generator.
It executes the same 6-D joint actions as the policy and records the resulting transitions. No IK
is used by online training or evaluation. Each retained demonstration lifts the cube and stays
within 10 mm of its goal for the final ten frames; table goals also require an open gripper.
Unrepresentable commands and unsuccessful episodes are rejected. Old 4-D Cartesian datasets
remain readable, but cannot be passed to the new 6-D trainer.

The compressed dataset schema is shared by simulation and real collection: fixed-horizon
observations, achieved and desired goals, normalized actions, rewards, termination flags, and
per-episode JSON metadata with `source` set to `sim` or `real`. Demo transitions remain in a
separate replay buffer and retain a fixed 50% batch share throughout RLPD training.

The earlier BC-gated SAC diagnostic remains in `scripts/train_so101_sac.py`; it is not used
by the RLPD entry point. Official Fetch and older SO-101 SAC experiments remain available below.

### Export and test a deployment candidate

The current actor needs 37 observation values plus a 3-D goal and the checkpoint's frozen
normalization statistics. `so101/goal_policy.py` loads this contract on the CPU. The older
25-D joint actors remain evaluable with command history disabled. Their checkpoints cannot
initialize or resume the new 37-D learner. The older Cartesian `SACPolicy` is a different format.

```bash
python scripts/export_goal_policy.py --checkpoint RUN/best_checkpoint.pt \
  --output data/deployment/actor.pt
python scripts/evaluate_goal_policy.py --policy data/deployment/actor.pt \
  --output data/deployment/evaluation --episodes 100
```

Use `--arm-action-scale 0.2` to test smaller arm offsets at the same 25 Hz; gripper
opening is unchanged. `--record-seed SEED` saves a video and an FK check of each proposed
command without filtering the simulation actions. The report separates goal proximity,
contact-confirmed lift, and released, stationary 10 mm table placement. These commands
run simulation only; the live RGB-D-to-robot policy loop is not implemented yet.

Real execution additionally needs verified joint/FK coordinates and camera-to-robot
registration. A checkerboard-frame camera calibration cannot be used as robot coordinates.
The real servo already has latency: do not add the simulated delay queues to hardware.

### Fit native actuator gains offline

```bash
pip install -e '.[sysid]'
python scripts/fit_actuator.py --data-root data/so101_sysid \
  --output data/so101_sysid/native_pd_fit
```

The fitter replays the intern CSVs' actual quantized commands and timestamped feedback,
including gradual returns, in the entire six-joint MuJoCo model. It fits positive native
kp/kv values with bounded least squares, balancing joints in angular units. Diagnostic
retests are held out where available; otherwise a recording or final trial pair is reserved.
It preserves the existing assumed 40 ms arm / 80 ms gripper delays, inertias, passive damping,
friction and torque limits. `--fit-friction` separately tests native joint friction too;
neither mode adds a servo layer or changes hardware PID registers.

`actuator_profile.json` and `validation.png` report full-trace and first-0.5-second errors.
Reduced trajectory RMSE alone does not establish an accurate transient or steady response.
The checked-in `configs/actuator_sysid_candidate.json` is a candidate from the initial
recordings, not a replacement for the training defaults. Test it explicitly with
`evaluate_goal_policy.py --actuator-profile PROFILE`; this does not adapt the actor.

Earlier SO-101 Fetch-shaped diagnostic:

```bash
MUJOCO_GL=egl python scripts/train_so101_parity_sac.py \
  --run-dir runs/so101-parity-seed0 \
  --steps 1000000 \
  --seed 0
```

Legacy history/curriculum experiment:

```bash
MUJOCO_GL=egl python scripts/train_gc_sac.py \
  --run-dir runs/so101-seed0 \
  --steps 1000000 \
  --seed 0
```

Official Fetch control baseline:

```bash
MUJOCO_GL=egl python scripts/train_fetch_sac.py \
  --run-dir runs/fetch-seed0 \
  --steps 1000000 \
  --seed 0
```

Fetch uses SAC; the current SO-101 run uses its RLPD extension. Both share running normalization,
sparse goal reward, and sample-time future HER with `k=4`. Their controller and horizon
intentionally differ because SO-101 training uses actions the physical arm can execute.

Evaluate an exported SO-101 policy with the fixed 20-task suite:

```bash
python scripts/evaluate_gc_sac.py \
  --policy runs/so101-seed0/policy_001000000.pt \
  --output runs/so101-seed0/evaluation.json
```

## Hardware preparation

Hardware support is intentionally not installed in the default environment:

```bash
python -m pip install -e '.[hardware]'
```

The camera workflow is `capture_checkerboard.py -> calibrate_camera.py ->
measure_camera_accuracy.py`. `measure_servo_response.py` is dry-run by default and requires both
`--execute` and an interactive `MOVE` confirmation before it can move the arm. Replace all default
motion limits with measured values before physical policy execution.

The camera, policy inference, rate limits, FK check, and robot control run locally on the M1 Mac.
The GPU server is used only for training.

### D435i connection check

Use a fixed overhead camera about 60–70 cm above the table and a fixed oblique camera about
50–70 cm from the work area, looking down at about 45 degrees. Both should cover the tabletop
and the full 20 cm lift volume. Attach cameras by serial number after identifying their views.

Install the official `pyrealsense2` SDK separately from the robot driver. On Linux, use
`python -m pip install pyrealsense2`. On Apple Silicon, the tested version is librealsense
`v2.59.1`, built outside this repository into the existing `so101` conda environment:

```bash
conda activate so101
brew install cmake libusb pkg-config
git clone --depth 1 --branch v2.59.1 https://github.com/realsenseai/librealsense.git \
  "$HOME/.cache/so101/librealsense-v2.59.1"
cmake -S "$HOME/.cache/so101/librealsense-v2.59.1" \
  -B "$HOME/.cache/so101/librealsense-v2.59.1/build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_INSTALL_PREFIX="$CONDA_PREFIX" \
  -DFORCE_RSUSB_BACKEND=ON -DBUILD_PYTHON_BINDINGS=ON \
  -DPYTHON_EXECUTABLE="$CONDA_PREFIX/bin/python" \
  -DPython_EXECUTABLE="$CONDA_PREFIX/bin/python" \
  -DPYTHON_INSTALL_DIR="$CONDA_PREFIX/lib/python3.12/site-packages/pyrealsense2" \
  -DBUILD_SHARED_LIBS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_TOOLS=OFF \
  -DBUILD_GRAPHICAL_EXAMPLES=OFF -DBUILD_GLSL_EXTENSIONS=OFF \
  -DBUILD_WITH_DDS=OFF -DCHECK_FOR_UPDATES=OFF -DENABLE_STATS=OFF \
  -DBUILD_ROSBAG2=OFF -DBUILD_RS2_ALL=OFF
cmake --build "$HOME/.cache/so101/librealsense-v2.59.1/build" --parallel 6
cmake --install "$HOME/.cache/so101/librealsense-v2.59.1/build"
```

See the [official macOS SDK instructions](https://github.com/realsenseai/librealsense/blob/master/doc/installation_osx.md).
macOS USB access can require sudo; the current SDK does not support RealSense Viewer on macOS.
Use the headless connection check below. It never sends robot commands or changes firmware.

```bash
python scripts/check_realsense.py --list
python scripts/check_realsense.py --output data/cameras/check_001 --seconds 15
# With USB 2 cables, explicitly request the lower-bandwidth supported profile:
python scripts/check_realsense.py --usb2 --output data/cameras/check_usb2_001 --seconds 15
# Lower resolution, faster depth on USB 2:
python scripts/check_realsense.py --usb2-lowres \
  --output data/cameras/check_usb2_lowres_001 --seconds 15
```

| Option | RGB | Depth |
|---|---|---|
| default (USB 3) | 1280×720, 30 fps | 848×480, 30 fps |
| `--usb2` | 640×480, 30 fps | 640×480, 15 fps |
| `--usb2-lowres` | 424×240, 30 fps | 480×270, 60 fps |

The two USB 2 flags are mutually exclusive. These are requested rates, not measured results.
Exact profiles are checked on each camera before streaming; unsupported settings fail without
fallback. The lower-resolution mode needs a new position-accuracy check for the 3 cm cube.
The script does not silently downgrade a USB 3 request. If device access fails on macOS, rerun
with `sudo` and the absolute path to the conda Python executable.

Capture now uses **independent sensor callbacks** for all four streams, without SDK RGB-D
frameset matching. Callbacks only keep timing/ID metadata and one last frame; images and logs
are written after acquisition. All streams use the same host time window after two seconds of
warmup. Each serial-number subdirectory contains `frames.csv`, the final RGB image `color.png`,
unmodified 16-bit `depth_raw.png`, and `depth_preview.png` (0.15–1.0 m visualization).

`session.json` schema version 2 stores separate `capture.color` and `capture.depth` summaries.
`unique_hz` is distinct received-frame count divided by the full measurement window, including
any quiet periods. `device_counter_hz` is an inference from device timestamps and frame IDs,
not received FPS. Summaries include repeats, counter gaps/resets, callback interval median/p95/max,
callback overhead, and the final depth image's valid-pixel fraction. Gaps do not identify the
cause of acquisition loss. SDK/firmware versions, USB link type, and factory calibration are saved.
Existing schema version 1 logs are preserved and still describe the earlier frameset receiver.

Each CSV row is one stream callback with a `stream` label, frame ID, device timestamp/domain,
and host callback start/end timestamps (integer ns). Host callback times are not exposure times;
timestamps in different device clock domains cannot be compared directly. Ctrl-C and acquisition
errors save the partial logs and status during cleanup; a forced kill cannot run that cleanup.
Raw depth is in its native camera coordinates, **not aligned to RGB**, even if image dimensions
match. This connection test uses default exposure settings and does not synchronize cameras.
After checking both views and frame rates, set exposure/white balance and calibrate each fixed
camera to the common table frame before estimating cube positions.

### One-camera RGB-D coordinates

`rgbd_camera.py` uses one serial-selected D435i and the measured USB 2 low-resolution profile.
The default board pitch is 37.5 mm and the red cube side is 31.8 mm. Training settings are
unchanged. The estimator returns the existing xyz/detected/confidence contract; confidence
is a binary validity flag for an accepted geometric fit, not a calibrated probability.

First fix the camera over the working volume, lay the checkerboard flat on the table, and
capture its entire image. On macOS, use sudo with the absolute conda Python path if necessary:

```bash
python scripts/rgbd_camera.py capture --serial SERIAL --mode usb2-lowres \
  --output data/cameras/rgbd_board_001
```

The snapshot stores paired native RGB/depth, factory calibration, frame IDs, timestamps and
supported exposure metadata. `checkerboard.png` marks corner 0 and the board's column/row axes.
Detection tries 8×8 internal corners, then 7×7 (an 8×8-square board). Inspect the marked origin;
an unmarked checkerboard can be ambiguous under a 180-degree rotation.
If the sector-based detector fails, a classic detector with subpixel refinement is tried;
this also detects the recorded low-resolution blue-and-white board.

For initial perception measurements, use `calibrate --board-frame` instead of
`--origin-xy-m`: corner 0 is the origin, +x follows the red column arrow, and +z points
above the printed plane. The resulting file records `reference_frame: checkerboard`;
it has no measured registration to the robot base.

Calibrate offline using the **physical table coordinates of that first inner corner**, its
column-axis yaw, and printed-surface height. X/Y/YAW/HEIGHT below must be replaced by measured
values. Use the robot mount as the table origin for deployment, as in simulation:

```bash
python scripts/rgbd_camera.py calibrate --snapshot data/cameras/rgbd_board_001 \
  --square-mm 37.5 --cube-mm 31.8 --origin-xy-m X Y --yaw-deg YAW \
  --board-height-mm HEIGHT --output data/cameras/rgbd_calibration.json
```

This uses SDK factory intrinsics and checkerboard PnP, reports reprojection error and a separate
depth-versus-board-plane check, and saves the camera-to-table transform. It also generates
`rgbd_calibration.points.csv`: nine known printed intersections, with cube-center height
15.9 mm above the board. Add `--validation-heights-mm 0 50 100 150` only when those spacer
heights are independently measured; elevated points use the center board intersection.

```bash
# Keep the red cube visible to measure 25 Hz estimation, without robot commands.
python scripts/rgbd_camera.py benchmark --calibration data/cameras/rgbd_calibration.json \
  --seconds 30 --output data/cameras/rgbd_benchmark_001

# At each prompt, align the cube's bottom-face center over the named printed corner.
python scripts/rgbd_camera.py accuracy --calibration data/cameras/rgbd_calibration.json \
  --points data/cameras/rgbd_calibration.points.csv --seconds 2 \
  --output data/cameras/rgbd_accuracy_001
```

Coordinates come from projecting native depth points into the RGB mask with factory
intrinsics/extrinsics, fitting a visible square face, and moving half a cube side inward along
its normal. Cube rotation is allowed. Too few points, incomplete/incorrect face dimensions,
stale RGB (>100 ms) and excessive pairing skew (>25 ms) are rejected. Current geometric
tolerances are 2.5 mm for plane inliers and 6 mm for face side lengths. No position smoothing
or table-height substitution hides failed observations. Vectorized projection verifies the
D435i's zero-distortion factory profiles; nonzero distortion fails explicitly.

Each point saves raw observations and a paired snapshot. `session.json` reports per-frame
position error, bias and jitter, missed 40 ms deadlines, repeated RGB/depth IDs, and **fresh valid
xyz per second**. Position accuracy requires independently placed cube centers; manually
aligning to printed corners has its own uncertainty and does not independently validate robot
base registration. Camera movement or a stream-profile change requires recalibration.

Timing includes snapshot copying, depth/RGB projection, segmentation and cube fitting, with
stale schedule slots skipped. Host callback-to-xyz age is measured directly. SDK-reference and
exposure-midpoint ages use SDK global clock mapping (and D435i metadata when supported); they
are estimates, not an independently verified optical latency measurement. Hardware-clock
timestamps are never subtracted from host epoch time. Negative SDK ages remain visible and
are counted. The benchmark does not execute policy inference or send servo commands.

### Single-joint system identification

Activate `so101` and install the hardware extra above. Start with one clear, calibrated pose and
one joint. The default plan repeats -1° and +1° five times, relative to the same initial measured
pose. Each trial holds the baseline, applies the step, then returns to baseline. Other joints and
the gripper hold their initial targets. Durations round up to whole command periods.

```bash
# Inspect the plan without connecting to hardware.
python scripts/measure_servo_response.py --joint shoulder_pan --step-deg 1 --repeats 5

# Collect after replacing the port and the existing LeRobot calibration ID.
python scripts/measure_servo_response.py \
  --port /dev/tty.usbmodemXXXX --robot-id YOUR_CALIBRATED_ID \
  --joint shoulder_pan --step-deg 1 --repeats 5 \
  --command-hz 25 --sample-hz 100 \
  --output data/sysid/pan_pose1 --execute

# Reanalyze any saved session without connecting to the arm.
python scripts/measure_servo_response.py --analyze data/sysid/pan_pose1
```

`--output` is a new or empty directory. The existing `--execute` + `MOVE` gate remains. Joint
limits and FK checks reject all unsafe planned paths before sending any motion command. There
is no command smoothing or IK in this measurement. If the arm does not return within 0.5° of
its measured baseline, acquisition stops before the next trial. Read/write failures and Ctrl-C
preserve the partial log. On exit, torque stays enabled and the last target is held; support the
arm before switching off power. If interrupted during a step, it stays at that target.

Commands are scheduled at 25 Hz and feedback polls at a target of 100 Hz. One loop serializes
all bus operations. Slow I/O skips stale slots instead of sending catch-up bursts. Actual rates,
interval jitter, deadline lateness, and skipped slots are measured rather than assumed. After
checking the 1° responses, use `--step-deg 1 3 5` or repeat at other poses with new output folders.

Each session contains:

- `session.json`: initial pose, planned/completed trials, calibration, driver configuration,
  package version, units, and completion/error status. Driver settings are configuration
  snapshots, not independent register measurements.
- `events.csv`: every read/write's scheduled, start, and end monotonic timestamps (integer ns),
  requested and driver-returned setpoints, all six measured positions, last command event ID,
  lateness, skipped slots, and errors. Arm angles use degrees; gripper opening uses 0–100.
- `trials.csv` and `analysis.json`: per-trial metrics and median/p95 grouped by amplitude and sign.
- `responses.png`: repeated target and feedback trajectories overlaid, with step transmission
  starting at time zero. Use `--no-plot` to analyze without matplotlib.

Analysis reports t10, t90, 10–90% rise time, settling time, overshoot, baseline noise, and steady
position error/gain. Settling requires the response to remain within max(5% of the step, 0.1°)
for at least 0.2 s. Missing crossings/settling are null. Incomplete trials are excluded explicitly.
Timestamps bound host driver calls: write completion is not a servo acknowledgement, and read
midpoints are not device sample timestamps. In particular, t10 includes servo dynamics and
feedback timing; it is not pure communication delay. Small-step responses do not identify
physical speed/acceleration limits. This script does not automatically alter simulation parameters.
