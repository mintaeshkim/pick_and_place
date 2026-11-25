# SO-101 zero-shot deployment on the Windows lab follower

Two new RGB actors are included: the 870k actor reports 97/100 placements and
97/100 lifts, and the 820k actor reports 92/100 placements and 95/100 lifts on
100 fixed simulation seeds. These are simulation results, not hardware success
rates. Use the 870k actor first, then compare the 820k actor from the same home
pose and scene. The original 800k actor remains available for comparison.

The policy uses wrist RGB, external RGB, measured follower joints/gripper, and
recent command history. It does **not** use the recorded depth images.

## 1. Policy and lab settings

Use this PC's existing `lerobot` environment. The current follower ID is
**`lab_follower_20261116`**, with calibration at:

```text
C:/Users/Huitae/.cache/huggingface/lerobot/calibration/robots/so_follower/lab_follower_20261116.json
```

The motor replacement was followed by follower recalibration and wrist-reference
alignment. Keep the live software wrist offset at 0 degrees. Do not copy another
computer's `my_follower` calibration over this file.

A copy of the current lab calibration is included in
[teleop/calibration/](teleop/calibration/README.md), with instructions for placing
it in another computer's LeRobot cache when deploying on this same physical arm.

The deployment entry point is now `python deploy.py`.
The shipped actors are RGB policies; neither requires depth. Training now
exports `policy.pt` directly, and offline export is also available through
`rl.policy.VisionJointPolicy.from_checkpoint(...).save(...)`.

In PowerShell from the repository root:

```powershell
conda activate lerobot
cd C:\Users\Huitae\pick_and_place
$So101Lab = Get-Content teleop/collection_config.json | ConvertFrom-Json
$So101RobotId = $So101Lab.follower_id
$So101Port = $So101Lab.follower_port
$So101Wrist = 'uvc:' + [string]$So101Lab.wrist_index
$So101External = 'realsense:' + [string]$So101Lab.external_serial
$So101Policy = 'data/deployment/visual_actor_870000_placement97pct.pt'
Test-Path $So101Policy
```

The current config resolves to ID `lab_follower_20261116`, follower COM10,
wrist `uvc:3`, and external `realsense:231522073036`. Check camera/COM identities
after reconnecting devices. The deployment UVC backend must be tested on Windows;
do not assume a previous recorder's camera index still points to the wrist.

Stop all teleop, recording, and camera-viewer processes before deployment. Connect
the follower supply and USB, wrist camera, and D435i. The leader is not used by
the deployed policy. Identify devices with:

```powershell
python -m serial.tools.list_ports -v
python -m robot.check_camera --list
```

Native input sizes must match the exported policy: wrist RGB 640x360 and external
RGB 640x480 at 30 camera FPS. The control/inference loop runs at 25 Hz. The external
image is center-cropped to 640x360 and both views resize to 160x90 for the actor.

## 2. Match the training start pose and scene

- Manually/through teleop set shoulder pan 0 degrees, shoulder lift -43, elbow
  flex 38, wrist flex 55, wrist roll 0, and gripper opening 30/100. Stop teleop
  afterward to free the COM port. The deployment runner does not home the robot.
- For the first trial, place the green frame centre about 24 cm directly in front
  of the robot base on the white tabletop, and the 14 g red cube about 9 cm to
  the side of the frame centre, completely outside the frame.
- Check camera mounts, orientation, tabletop coverage and object appearance
  against the training scene. The local scene now lives at `task/assets/scene.xml`;
  its camera height is 42 cm. Editing that XML does not retrain a shipped actor.

![Simulated start-pose inputs: wrist RGB on the left, external RGB on the right](data/deployment/sim_home_wrist_external.png)

## 3. Sensor and inference dry run: five seconds

Run only after `Test-Path $So101Policy` returns `True`:

```powershell
python deploy.py --policy $So101Policy --port $So101Port --robot-id $So101RobotId --wrist $So101Wrist --external $So101External --steps 125 --output runs/hardware/dry_870k_001
```

This omits `--execute`, so it sends **zero policy position commands**. It is not
an electrically passive diagnostic: the LeRobot driver disables/re-enables torque
while configuring the servos. Support the arm during connection.

Confirm the runner prints `Policy step 870,000`.
Inspect `runs/hardware/dry_870k_001/session.json`: `status` should be `completed`,
`commands_sent` must be 0, and `read_hz` should be close to 25. Confirm the initial
measured pose, camera identities and fresh-frame timing. Inspect the saved native
and actor RGB previews, especially external cropping and wrist orientation:

```powershell
Invoke-Item runs/hardware/dry_870k_001/wrist_actor.png
Invoke-Item runs/hardware/dry_870k_001/external_actor.png
```

A completed dry run on this Windows setup is still required. It has not been
established merely by the simulation tests, calibration check or RGBD recording.

## 4. First supervised motion test: one second

After reviewing a successful dry run and restoring the starting pose:

```powershell
python deploy.py --policy $So101Policy --port $So101Port --robot-id $So101RobotId --wrist $So101Wrist --external $So101External --execute --steps 25 --output runs/hardware/motion_870k_001
```

Observe initial motion direction and table/cable clearance. Velocity and
acceleration limits are enforced, but runtime FK collision checking is disabled.
Ctrl+C stops further commands and leaves torque enabled. Keep the power switch
accessible and support the arm before disconnecting power when necessary.

## 5. Full zero-shot trial: up to ten seconds

After the short test passes, restore the same start pose and object arrangement:

```powershell
python deploy.py --policy $So101Policy --port $So101Port --robot-id $So101RobotId --wrist $So101Wrist --external $So101External --execute --steps 250 --output runs/hardware/trial_870k_001
```

Use a new output directory for every run. The operator judges success: cube
lifted, entirely inside the frame on the table, stationary, and clear of the
released gripper. The hardware runner does not automatically detect this success
or reset the scene. Hardware performance remains an experiment; the simulated
success rate is not a hardware guarantee.

## Compare the 820k policy

Restore the same starting pose and scene, then switch the selected actor:

```powershell
$So101Policy = 'data/deployment/visual_actor_820000_placement92pct.pt'
python deploy.py --policy $So101Policy --port $So101Port --robot-id $So101RobotId --wrist $So101Wrist --external $So101External --steps 125 --output runs/hardware/dry_820k_001
```

Check the new dry run before enabling motion, and use separate output directories
for the 820k motion tests. If motor-position reads fail again, stop and resolve
motor power, temperature and serial connections before another policy trial.

## New deployment stages (Windows)

The new `check`, `test` and `run` stages keep camera streams and the arm connected
while checking them. On Windows, always pass the lab identifiers explicitly;
automatic wrist discovery and the `devices` stage currently target macOS.
Use the PowerShell variables from section 1, then:

```powershell
python deploy.py check --policy $So101Policy --port $So101Port --robot-id $So101RobotId --wrist $So101Wrist --external $So101External
python deploy.py test --execute --policy $So101Policy --port $So101Port --robot-id $So101RobotId --wrist $So101Wrist --external $So101External
python deploy.py run --execute --policy $So101Policy --port $So101Port --robot-id $So101RobotId --wrist $So101Wrist --external $So101External
```

`check` sends no position targets. `test` and `run` first check both streams and
the follower for five seconds, then home the arm and execute respectively one
second or the policy horizon (10 seconds for the shipped actors). These two
stages **move the arm during homing as well as policy execution**. Keep the
path clear and gripper empty during homing. They refuse homing if any arm
joint starts more than 45 degrees from home. Fresh timestamped output folders
are created automatically under `runs/hardware/`.

The existing explicit `--steps` commands above remain available, with manual
homing unless `--home` is explicitly added. Do not combine `--steps`, `--home`
or `--home-only` with a stage name.

## New 650k SysID policy

The new RGB actor is `data/deployment/visual_actor_650000_placement95pct.pt`.
Its reported 95/100 placement result is from simulation. It was trained with the
new 40 ms SysID actuator profile, whereas the older exported policies retain
compatibility with the original robot model. The default deployment actor is
still 870k unless `--policy` is supplied explicitly.

With the PowerShell lab variables from section 1:

```powershell
$So101Policy = 'data/deployment/visual_actor_650000_placement95pct.pt'
python deploy.py check --policy $So101Policy --port $So101Port --robot-id $So101RobotId --wrist $So101Wrist --external $So101External
```

The repository now also includes `sysid.py` for camera-free six-axis capture,
held-out validation and offline model fitting. Preview its new protocol without
moving the arm:

```powershell
python sysid.py --port COM10 --robot-id lab_follower_20261116
```

This is a different capture schema from the older measurements in
`runs/sysid_20261124`. Those logs and their limitations remain preserved; the
new fitter does not automatically convert them into a validated robot profile.
Do not run the new capture with `--execute` before reviewing its larger trial
amplitudes, homing requirements and hardware clearance. Fitting does not update
motor firmware or edit the active XML. Its optional analysis dependencies are
SciPy and Matplotlib; keep the working hardware environment intact.
