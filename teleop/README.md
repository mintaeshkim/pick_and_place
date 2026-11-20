# SO-101 teleoperation source snapshot

This folder contains a copy of the local working LeRobot source from
`C:\Users\Huitae\lerobot`, whose origin is
<https://github.com/huitaehan/HRL_SO101>.
The source checkout was at commit `54633d85adba46f70f15e276412f326fb5fc89dd`.
See `source_manifest.json` for the SHA-256 hashes of all copied files.

## Contents

- `lerobot/src/lerobot/`: the complete Python source package, including the
  recorder, teleoperator, follower, motors, cameras, dataset writer and processors.
- `lerobot/pyproject.toml`, `uv.lock`, `setup.py`, `MANIFEST.in`: original
  packaging and dependency files, unchanged.
- `lerobot/README.md`: the upstream project's instructions, with example ports
  that must be checked against the actual connected hardware.

The package is kept together because the recorder imports many supporting modules;
copying just its script would leave unresolved dependencies. Git metadata, cached
bytecode, virtual environments, datasets, model outputs and calibration files
were not copied in the original source snapshot. Current lab calibration files
are now provided separately in [calibration/](calibration/README.md).
The original local checkout was not modified.

## Use the copied source with the existing environment

The existing `lerobot` Conda environment uses Python 3.12 and LeRobot 0.6.2.
Its editable installation currently points at the original local checkout.
To explicitly select this copied source for the current terminal:

```powershell
conda activate lerobot
cd C:\Users\Huitae\pick_and_place\teleop\lerobot
$env:PYTHONPATH = Join-Path $PWD 'src'
python -c "import lerobot; print(lerobot.__file__)"
python -X utf8 -m lerobot.scripts.lerobot_record --help
python -X utf8 -m lerobot.scripts.lerobot_teleoperate --help
```

The printed import path must contain `pick_and_place\teleop\lerobot\src`.
These help commands do not start recording or command the arms.
`-X utf8` avoids a Windows console encoding error in the help text.
Close this terminal when finished to discard its `PYTHONPATH` setting.
Use module commands here, rather than relying on an installed CLI that might
resolve to a different environment or source checkout.

This setup does not install or update dependencies. In particular, this
snapshot is LeRobot 0.6.2, while the parent pick-and-place project's optional
hardware extra specifies LeRobot >=0.7. Keep their environments separate.

## Before the first recording

Confirm the follower and leader COM ports, existing calibration IDs/files, and
the two camera identities (D435i external and USB wrist). Then prepare a fresh,
local-only dataset output and verify the observation/action conventions needed
for later GC-RLPD training. Do not reuse example COM ports without checking them.

Teleoperated LeRobot datasets require an adapter before use with this repository's
GC-RLPD replay format.

## Teleop data collection

Use the existing `lerobot` Conda environment from the repository root. This
workflow records real leader-follower demonstrations in LeRobot format; it does
not upload them or convert them to the simulation GC-RLPD replay format.

### Devices and calibration

The current `collection_config.json` uses follower COM10, leader COM7, wrist
camera index 3 with DirectShow (700), and D435i serial 231522073036. Camera indices
can change after reconnecting devices; verify them rather than treating index 3
as a persistent identity. Calibration IDs are `lab_follower_20261116` and
`lab_leader_20261116`. The software wrist offset is **0 degrees**. The replacement
follower wrist was aligned through its stored calibration, not a live angle bias.

The wrist records 640x360 RGB; the external camera records 640x480 RGB, both
requested at 30 FPS. Depth is not recorded. Full captured images are retained;
any crop/resize for training is a later preprocessing step. In particular, a
640x480 to 640x360 center crop removes 60 pixels from each vertical edge and must
be reviewed for visibility before use.

Stop other arm/camera applications before recording. Check that both arms can
move through a clear path and that wrist-camera cables do not bind. The follower
moves toward the leader immediately when staging becomes live. Position the arms
similarly before launch. Stopping or final-save cleanup releases motor torque;
support the arm as needed. Do not move a powered follower by force.

Optional checks:

```powershell
conda activate lerobot
python -X utf8 teleop/check_arms.py --calibration-root C:/Users/Huitae/.cache/huggingface/lerobot/calibration --output runs/arm_check.json
python -X utf8 teleop/check_cameras.py --output runs/camera_check_002
```

`check_arms.py` reads calibration/position/torque registers without commanding
movement. `check_cameras.py` connects only cameras; use a fresh output directory.
To test normal teleop without recording, run `python -X utf8 teleop/live.py`.
It targets 60 Hz and reports its actual control rate. Close it before recording.
The recorder requests 30 Hz. Both use direct position targets with relative-target
clipping and injected perturbations disabled in the current configuration.

### Eight-episode direction plan

All cube starts must be completely outside the green frame. For this collection,
**left and right mean the left and right of the external-camera image**; they are
not inferred from robot +Y/-Y or the wrist image. Near/far are relative to the
robot base and frame:

- `between_arm_and_frame`: robot -> cube -> frame.
- `beyond_frame`: robot -> frame -> cube.
- `left`: cube to the frame's left in the external-camera image.
- `right`: cube to the frame's right in the external-camera image.

The stored `direction_reference` records this convention. Mintae requested two
successes from each side, some frame-position variation, the same arm starting
pose for each recording, and at least one second showing the settled cube after
release and gripper withdrawal.

| Episode shown here | Stored index | Cube direction | Frame layout |
|---|---|---|---|
| 1-2 | 0-1 | Between arm and frame | A |
| 3-4 | 2-3 | Image-left | B |
| 5-6 | 4-5 | Image-right | C |
| 7-8 | 6-7 | Beyond frame | D |

Move the frame within reach when changing layouts A/B/C/D. Layouts are manual
labels, not measured positions. Always inspect the actual cube location; a label
alone does not verify that an episode matches the plan.

### Record and advance between episodes

Preview the eight-episode configuration without hardware:

```powershell
python -X utf8 teleop/collect.py --use-current-pose
```

Start a **fresh** dataset folder (replace the example if it already exists):

```powershell
python -X utf8 teleop/collect.py --record --use-current-pose --output datasets/so101_eight_new_01
```

Relative output paths are under `teleop/`. In this manual-start mode, automatic
homing is disabled and numerical HOME angles are not enforced. The actual first
follower observation of every episode is saved in `episode_notes.json`. You are
responsible for manually returning to the same physical starting pose.

1. Staging teleop starts immediately; staging frames are not saved.
2. Follow the printed direction/layout, position the cube/frame, and manually
   restore the arm starting pose using the leader.
3. Click the terminal and press **Enter** to start recording. This confirms the
   scene and arms are ready; it does not wait for an angle match in this mode.
4. Lift the cube, place it inside the frame, release it, and withdraw the gripper.
   Once the cube is stationary, press **f**. The recorder captures at least one
   more second before asking for confirmation.
5. Type **y** and Enter to accept/save the episode. Any other answer retries it.
   **r** rejects the current recording; **q** stops the session. A 60-second
   recording timeout rejects the attempt. Failed attempts do not count.
6. After `Saved episode N; accepted K/8`, prepare the next direction/layout and
   return to the starting pose. Press Enter when ready. No new command is needed
   between episodes.

After the eighth save, the recorder finalizes the dataset and releases torque.
Success and settled-cube checks are operator confirmations, not image detections.

### Resume an interrupted collection

Stop the previous recorder first. Preserve the existing output directory:

```powershell
python -X utf8 teleop/collect.py --record --use-current-pose --resume --output datasets/so101_eight_new_01
```

Resume verifies the saved metadata, notes, timing files, FPS, plan, camera feature
shapes, and wrist mapping before opening hardware. It appends from the next
unsaved episode without replacing accepted ones. It refuses inconsistent or
unfinished episode bookkeeping for inspection. Without `--resume`, an existing
output directory is rejected rather than overwritten.

Historical config snapshots retain the plan that existed at the time. After a
reviewed relabel, the current `collection_config.json` and `episode_notes.json`
are authoritative; `annotation_history/` explains the correction. A dataset's
plan must match the current recording config to resume it.

### RGBD recorder: external depth plus both RGB views

`collect_depth.py` is a separate manual-start recorder. Existing `collect.py`,
`collect_homed.py`, and the eight-episode RGB dataset are unchanged. It saves all
of the existing robot/RGB/timing fields, plus **native depth and depth aligned to
external RGB**, both as lossless 16-bit PNGs. It does not use the LeRobot depth
video quantizer or encode metric depth through H.264.

Start with a camera-only test (no motor/arm connections):

```powershell
python -X utf8 teleop/collect_depth.py --check-cameras --output runs/rgbd_check_01
```

Close camera apps first and use a fresh check directory. This opens the wrist
camera and D435i together for five seconds, verifies updating RGB/depth buffers,
and saves RGB previews, numeric depth PNGs, a depth-colour visualization, and
`report.json` with observed frame rates, valid-depth fraction and calibration.
The visualization is for viewing only; the uint16 PNGs are the measured values.

Default modes are wrist RGB 640x360/30 FPS, external RGB 640x480/30 FPS, and
native Z16 depth 640x480/30 FPS. Aligned depth has the external RGB dimensions.
The D435i must report a USB 3 connection. Unsupported modes and USB 2 are rejected
with an error rather than silently lowering resolution or FPS. Native depth size
can be requested with `--depth-width` and `--depth-height`; `--fps` changes the
recording and camera rates together. Actual device mode support must be tested.

Preview a one-episode plan without hardware:

```powershell
python -X utf8 teleop/collect_depth.py --sample
```

Record one sample, then validate the printed dataset folder:

```powershell
python -X utf8 teleop/collect_depth.py --record --sample
python -X utf8 teleop/validate_depth_dataset.py teleop/datasets/sample_rgbd_<timestamp> --sample
```

Unlike the older RGB-only sample mode, **this RGBD recorder waits for Enter even
for a sample**. Staging teleop follows immediately, but saves no frames. Manually
set the arm start pose, arrange the requested cube/frame layout, then press Enter
to record. There is no automatic homing or numerical HOME gate. Use `f`, the
one-second settling tail, and `y` to save; `r` rejects/retries and `q` stops.

Eight episodes and resume use the same controls:

```powershell
python -X utf8 teleop/collect_depth.py --record --output datasets/so101_rgbd_eight_01
python -X utf8 teleop/collect_depth.py --record --resume --output datasets/so101_rgbd_eight_01
python -X utf8 teleop/validate_depth_dataset.py teleop/datasets/so101_rgbd_eight_01
```

The completed `teleop/datasets/so101_rgbd_eight_01` dataset is selected for Git
tracking. Its depth PNGs and RGB videos use Git LFS; collaborators should run
`git lfs install` and `git lfs pull` after cloning/pulling. The dataset README
documents the files, units, direction convention and validation command.

RGB-only datasets cannot be resumed as RGBD; they contain no recoverable measured
depth. Resume checks the depth settings/counts and camera calibration/profile in
addition to the normal dataset checks. New RGBD output folders remain locally
ignored by Git until explicitly selected for versioning.

Additional output:

```text
camera_calibration.json
depth/external_raw/episode_000000/frame_000000.png
depth/external_aligned/episode_000000/frame_000000.png
```

There is one PNG of each kind for **every saved robot sample**, including any
repeated camera buffer. The LeRobot feature `observation.depth.external.frame_index`
links its row to the episode-local depth frame. The timing row's `depth` block
contains the relative PNG paths, device frame IDs and SHA-256 hashes of decoded
uint16 pixels. Depth arrays are sidecars, not RGB-video features; consumers must
load the linked PNGs explicitly.

Read depth with `cv2.imread(path, cv2.IMREAD_UNCHANGED)` to retain uint16 values.
For valid pixels, `depth_metres = raw_value * depth_scale_m_per_unit` from
`camera_calibration.json`. Zero denotes invalid/missing depth. Do not assume all
devices use exactly 1 mm per unit. Calibration includes native/color/aligned
intrinsics, distortion coefficients, depth-to-color extrinsics, actual depth
scale, serial, firmware and USB mode. Rotation arrays are stored column-major.

The backend uses `rs.align(rs.stream.color)` on one SDK frameset, then publishes
RGB, native depth, aligned depth and metadata under a single lock. SDK frameset
pairing is recorded; it does not imply equal RGB/depth frame counters, simultaneous
exposure, or hardware synchronization with the wrist camera/robot. Each sensor's
device timestamp/domain/frame number and their common host buffer time are saved.
Commands are sent before camera copies. Depth PNG writes run in a bounded worker
queue; a full queue or write failure stops recording instead of dropping depth.
Rejected attempts discard their own depth PNGs after pending writes finish.

`validate_depth_dataset.py` performs the existing RGB/state/action/timing checks
and reads every native/aligned depth PNG to verify uint16 type, resolution,
pixel checksums, valid-pixel metadata, sensor pairing and row/file indices. It
rejects missing/extra depth files and entirely invalid aligned depth. Depth
accuracy and task success still require viewing the scene and recorded sample.
The current LeRobot loader returns the depth index; it does not automatically
decode these PNG sidecars into a depth tensor.

Offline tests:

```powershell
python -X utf8 -B -m unittest discover -s teleop -p test_depth_collection.py -v
```

### RGB-only one-episode pipeline test

```powershell
python -X utf8 teleop/collect.py --record --sample --use-current-pose
```

This saves one accepted episode in a fresh `sample_<timestamp>` folder. Unlike
the eight-episode manual mode, **both following and recording start immediately
after initialization**, without Enter. Prepare the scene and align the arms
before launching; otherwise initial follower alignment is included in the sample.
It retains all required data fields. Use the same `f`, `y`, `r`, and `q` controls.

### Saved data and handoff

| Field/file | Recorded content |
|---|---|
| `observation.images.wrist` | Wrist RGB video |
| `observation.images.external` | D435i RGB video; no depth |
| `observation.state` | Measured follower joints and gripper |
| `action` | Final target returned by follower `send_action` (`q_cmd`) |
| `action.requested` | Requested target after configured wrist mapping, before optional target clipping |
| LeRobot `timestamp` | Nominal frame index / recording FPS |
| `timing/episode_NNNNNN.jsonl` | Actual host state-read/send times, vectors, and per-camera timing metadata |
| `episode_notes.json` | Episode index, direction, frame layout, actual starting pose, operator success, tail marker |
| `start_pose.json` | Session's first/reference starting pose; not enforced in manual mode |
| `collection_config.json` | Device settings, episode plan, direction convention, recording mode |

Vector order is `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll,
gripper`. Five joint angles are in degrees; gripper is normalized 0-100, not
millimetres. Sent targets are host-side commands, not motor arrival acknowledgments.

Timing sidecars include Unix host time, monotonic state-read/send times, camera
buffer-ready times, and RealSense device timestamps, clock domains and frame
numbers. RGB buffers and camera metadata are copied under the same lock. Host
buffer-ready time is not an exposure timestamp. Cameras are not hardware
synchronized; repeated buffered frames are possible. Keep device and host clocks
separate. `camera_snapshot_end_ns` records completion of camera copies; commands
are sent before those copies to avoid adding camera work before the current send.

Send the **entire dataset directory**, including `data/`, `videos/`, `meta/`,
`timing/`, notes and configuration files. LeRobot may group several episodes into
one MP4 or parquet file; file count is not episode count. Do not crop videos
independently of their state/action rows and timing metadata.

Validate a completed dataset:

```powershell
python -X utf8 teleop/validate_dataset.py teleop/datasets/so101_eight_new_01
```

For a sample, add `--sample`. The validator checks episode coverage, labels against
the stored plan, finite/consistent vectors, frame indices, timestamp ordering,
camera metadata, settling-tail length, and decoded video dimensions/counts. In
manual-start mode it checks the first row against each episode's saved start,
**not** that every episode has the same starting pose. It cannot certify grasp
success, physical direction labels, or exposure synchronization. Review videos
and start-pose differences separately. `--skip-video-decode` omits video decoding
and must not be reported as a full video check.

### Reviewed dataset: so101_eight_final_01

`teleop/datasets/so101_eight_final_01` contains eight operator-accepted episodes
and 4,932 state/action rows. Both RGB streams were fully decoded with 4,932 frames
each: wrist 640x360, external 640x480. Every episode has a measured tail over one
second. Reviewed ending frames show the cube inside the frame with the gripper
withdrawn, and frame locations vary.

Direction annotations were corrected after reviewing episode start frames to the
paired order in the table above. Current notes, stored config, and the future
collection plan agree. Old annotations were backed up under
`teleop/annotation_backups/`; the dataset's `annotation_history/` records the change.

**Known limitation retained by request:** starting poses vary. Shoulder lift
ranges over about 22.8 degrees across all starts, with a maximum deviation of
about 17.9 degrees from episode 1. Measurements, starting-pose values, media and
timestamps were not changed during relabelling. This dataset includes all
requested signal channels but does not fully satisfy the identical-start-pose
instruction. Review sheets are under `runs/so101_eight_final_01_review/`; their
overlaid labels predate this correction. Use the current episode notes and the
table above for corrected directions.

### Optional follower homing before recording

For a copy of the recorder that homes **both arms before every episode and
retry**, use `collect_homed.py`:

```powershell
python -X utf8 teleop/collect_homed.py --sample
python -X utf8 teleop/collect_homed.py --record --sample
python -X utf8 teleop/collect_homed.py --record --output datasets/homed_eight_new_01
```

Without `--record` the command only previews the plan. With it, both arms home
together to `[0, -43, 38, 55, 0, 30]` at up to 30 degrees/s (gripper: 40 points/s).
These are trajectory speed limits, not a guarantee the hardware reaches that
speed. Existing catch-up pauses, calibrated-range checks and the independent
5-degree tracking-error stop remain active. `--home-speed-deg-s` and
`--home-gripper-speed` change the trajectory rates.

After homing, **both arms remain powered and hold HOME** while the operator
arranges the cube/frame. Take hold of the leader handle and press a fresh Enter.
The leader torque turns off, follower tracking starts, and the first saved frame
begins the demonstration. Enter typed during homing is discarded. Homing and
scene preparation are excluded from dataset frames and logged under
`homing/episode_NNNNNN_attempt_NNN.json`. No countdown or second Enter is needed.

Use the same `f`/one-second tail/`y` save controls as the manual recorder. Saving
an episode, pressing `r`, or rejecting at the confirmation prompt starts another
automatic homing sequence before the next attempt. Release the leader and keep
both paths clear before that transition. `q` cancels preparation or recording;
cleanup releases torque. Do not rearrange the scene until both arms hold HOME.

Resume a dataset created by this recorder with:

```powershell
python -X utf8 teleop/collect_homed.py --record --resume --output datasets/homed_eight_new_01
```

It refuses to resume the earlier manual-start dataset or a different HOME target.
Data fields, encoding, direction plan, notes and validator match `collect.py`.
The manual recorder and its existing datasets are unchanged by this copy.

A separate entry point excludes follower homing from saved demonstration frames:

```powershell
python -X utf8 teleop/collect_after_home.py --sample
python -X utf8 teleop/collect_after_home.py --record --sample
```

The first command is an offline preview. The second homes only the follower to
configured `start_pose` at 5 degrees/s, holds it, and waits for manual leader
alignment. Both arms must match HOME and each other within the configured
3-degree/5-gripper-point tolerances for 0.5 seconds. Recording then starts without
Enter. Homing positions/times are saved separately in `startup_homing.json`.
The same videos, states, commands, timing and finish controls are used.
Omit `--sample` for eight episodes; automatic homing occurs only at session start.
Use the normal manual-start recorder above when numerical HOME gating is unwanted.

`collect.py --record --sample --home-both` is a separate supervised trial mode
that actively homes both arms, releases the leader after a countdown, and records
one sample. It is not the normal manual collection workflow. Inspect the complete
joint-space path and wrist cable clearance before any powered homing.

Offline regression checks:

```powershell
python -X utf8 -B -m unittest discover -s teleop -p test_collection.py -v
```

## Optional automatic startup homing

The configured optional homing target is `[0, -43, 38, 55, 0, 30]` in joint order
with gripper in 0-100. The earlier +90-degree wrist target was reverted. The live
software wrist offset is 0 degrees. Normal manual collection does not move to or
enforce this target. Automatic homing remains disabled by default.

The optional `auto_home_on_start` runs a gradual move to `start_pose` once after
connection and before recording. It does not reset between episodes and does not
move the leader. Both `auto_home_on_start` and `home_pose_verified` are currently
false. Do not enable the latter until the real pose correspondence and unobstructed
joint-space path (including wrist cable clearance) have been verified. A matching
calibration file alone does not establish either. This is not a collision planner.

Homing limits target changes to 10 degrees/second for the arm and 20 percentage
points/second for the gripper by default. It checks calibration, calibrated joint
limits, tracking error, timeout and `q` cancellation. Between startup and leader
pickup, the follower holds its current target. Startup seeds the position target
with measured raw encoder positions before enabling torque, rather than using a
stale stored target. On homing failure, recording aborts and the collector's
disconnect cleanup disables torque; support the arm before interrupting it.

After the first physical verification, enable both flags in the config to use
startup homing. Ensure the path is clear on every subsequent run. Verify the
leader pickup and one short trial before collecting the final eight episodes.

### First bounded physical test

With the other joints supported and the wrist cable clear, preview a wrist-only
step toward the training target:

```powershell
python -X utf8 teleop/test_wrist_motion.py
```

The preview reads registers only. To execute that limited test from your own
terminal while watching the arm:

```powershell
python -X utf8 teleop/test_wrist_motion.py --execute
```

It requires all motors initially torque-off, seeds the wrist goal from its measured
raw position, and enables only the wrist-roll motor. The move is limited to three
degrees toward the configured wrist HOME, at one degree/second. `q` or Ctrl+C
stops the test; tracking error/timeout also abort. Cleanup disables wrist torque,
so keep the rest of the arm supported throughout. A completed report is saved in
the parent project's `runs/`. This does not validate the full homing trajectory,
change the pose-verification flag, or record a demonstration.

### Supervised full HOME verification

After the wrist direction and clear path have been confirmed, use:

```powershell
python -X utf8 teleop/move_home.py
python -X utf8 teleop/move_home.py --execute
```

The first command is read-only. The second is the supervised physical test:
it moves only the follower toward the configured training HOME at 2 degrees/s
for arm joints and 5 percentage points/s for the gripper. All joints must
initially be torque-off and in position mode, with matching calibration.
`q` stops the trajectory. At completion (or an ordinary motion-check failure),
the follower holds its pose so the operator can inspect it; support the arm and
press Enter before releasing torque. Ctrl+C/failure cleanup also releases torque.
The leader and cameras are not connected by this tool. It records a diagnostic
JSON, not a demonstration. It does not enable persistent automatic homing or
assert physical pose correspondence; confirm the endpoint before enabling that.
