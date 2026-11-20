# SO-101 zero-shot deployment on the Windows lab follower

The pulled deployment guide selects the 800k visual actor and reports 87
placements and 89 lifts in 100 fixed simulation trials, plus matching actions
between its Mac runner and simulator on three observations. Those are
simulation/software checks, not a verified hardware success rate. The exported
actor is included in this checkout; hardware evaluation is still pending.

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

Use the included [800k visual actor](data/deployment/visual_actor_800000.pt).
If exporting a different full checkpoint instead, its matching `run_config.json`
must be available. Choose a fresh output path:

```powershell
python -m scripts.export_vision_policy --checkpoint PATH_TO_VISUAL_CHECKPOINT --output data/deployment/visual_actor_custom.pt
```

The older local state-policy checkpoints are not substitutes for a visual actor.

In PowerShell from the repository root:

```powershell
conda activate lerobot
cd C:\Users\Huitae\pick_and_place
$So101Lab = Get-Content teleop/collection_config.json | ConvertFrom-Json
$So101RobotId = $So101Lab.follower_id
$So101Port = $So101Lab.follower_port
$So101Wrist = 'uvc:' + [string]$So101Lab.wrist_index
$So101External = 'realsense:' + [string]$So101Lab.external_serial
$So101Policy = 'data/deployment/visual_actor_800000.pt'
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
python -m scripts.check_realsense --list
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
  against the training scene. The local simulation can be previewed with
  `python -m scripts.preview_vision --help` for supported preview options.

![Simulated start-pose inputs: wrist RGB on the left, external RGB on the right](data/deployment/sim_home_wrist_external.png)

## 3. Sensor and inference dry run: five seconds

Run only after `Test-Path $So101Policy` returns `True`:

```powershell
python -m scripts.deploy_so101_vision --policy $So101Policy --port $So101Port --robot-id $So101RobotId --wrist $So101Wrist --external $So101External --steps 125 --output data/deployment/dry_001
```

This omits `--execute`, so it sends **zero policy position commands**. It is not
an electrically passive diagnostic: the LeRobot driver disables/re-enables torque
while configuring the servos. Support the arm during connection.

Confirm the runner prints `Policy step 800,000`.
Inspect `data/deployment/dry_001/session.json`: `status` should be `completed`,
`commands_sent` must be 0, and `read_hz` should be close to 25. Confirm the initial
measured pose, camera identities and fresh-frame timing. Inspect the saved native
and actor RGB previews, especially external cropping and wrist orientation:

```powershell
Invoke-Item data/deployment/dry_001/wrist_actor.png
Invoke-Item data/deployment/dry_001/external_actor.png
```

A completed dry run on this Windows setup is still required. It has not been
established merely by the simulation tests, calibration check or RGBD recording.

## 4. First supervised motion test: one second

After reviewing a successful dry run and restoring the starting pose:

```powershell
python -m scripts.deploy_so101_vision --policy $So101Policy --port $So101Port --robot-id $So101RobotId --wrist $So101Wrist --external $So101External --execute --steps 25 --output data/deployment/motion_001
```

Observe initial motion direction and table/cable clearance. Velocity and
acceleration limits are enforced, but runtime FK collision checking is disabled.
Ctrl+C stops further commands and leaves torque enabled. Keep the power switch
accessible and support the arm before disconnecting power when necessary.

## 5. Full zero-shot trial: up to ten seconds

After the short test passes, restore the same start pose and object arrangement:

```powershell
python -m scripts.deploy_so101_vision --policy $So101Policy --port $So101Port --robot-id $So101RobotId --wrist $So101Wrist --external $So101External --execute --steps 250 --output data/deployment/trial_001
```

Use a new output directory for every run. The operator judges success: cube
lifted, entirely inside the frame on the table, stationary, and clear of the
released gripper. The hardware runner does not automatically detect this success
or reset the scene. Hardware performance remains an experiment; the simulated
success rate is not a hardware guarantee.
