# SO-101 zero-shot deployment with the 800k visual policy

This guide uses the [released 800k RGB actor](data/deployment/visual_actor_800000.pt). In its original evaluation on 100 fixed simulation seeds, it lifted the cube in **89 episodes** and placed it successfully in **87**. These are not hardware success rates.

The actor uses wrist RGB, external RGB, measured joint and gripper positions, and recent command history. For a new policy, replace the example `--policy` path with the exported `policy.pt`. An RGB-D policy also reads depth aligned to external RealSense RGB; the wrist stays RGB-only. Start with the read-only check for every new policy.

## 1. Connect the arm and both cameras to the Mac

Connect the follower's USB cable and motor power supply, the wrist camera, and the external D435i. The drivers are installed in the Mac's `so101` environment, and the `my_follower` calibration file is present on the Mac. Run the following commands in the same terminal.

```bash
cd /Users/mintaekim/Desktop/hrl/so101/pick_and_place
conda activate so101

python -m serial.tools.list_ports -v
python -m robot.check_camera --list
lerobot-find-cameras opencv --output-dir data/deployment/camera_ids
```

Identify the **follower's serial port**, the **OpenCV index of the wrist camera**, and the **serial number of the external D435i**. The external camera used in the previous experiment was `231522073036`. Both cameras supply RGB at 30 fps, with **640×360** for the wrist and **640×480** for the external view.

## 2. Match the training start pose and scene

- Use teleoperation to set the joints near `shoulder_pan 0°`, `shoulder_lift −43°`, `elbow_flex 38°`, `wrist_flex 55°`, and `wrist_roll 0°`. Set the gripper opening to `30/100`. Exit teleoperation to release the serial port. The deployment runner starts from the arm's current pose.
- For the first trial, put the green frame on the white tabletop with its center about **24 cm directly in front of the robot base**. Put the center of the **14 g red cube** about **9 cm to the side of the frame center**.
- The image below shows what the policy sees at this starting pose, with the **wrist view on the left** and the **external view on the right**. In the external view, compare the direction from which the arm enters the image and the apparent sizes and positions of the frame and cube.

![Policy inputs at the simulated start pose, with wrist RGB on the left and external RGB on the right](data/deployment/sim_home_wrist_external.png)

## 3. Check the sensors and policy inference for five seconds

Replace the example `so101_port` and `so101_wrist` values with the ones identified in step 1. Use `my_follower` with the arm that corresponds to that calibration file. If your terminal already has a `so101_trial` function, rerun its definition below to select the 800k actor.

```bash
so101_port=/dev/tty.usbmodem5B610329481
so101_wrist=uvc:0
so101_external=realsense:231522073036

so101_trial() {
  python deploy.py \
    --policy data/deployment/visual_actor_800000.pt \
    --port "$so101_port" --robot-id my_follower \
    --wrist "$so101_wrist" --external "$so101_external" "$@"
}

so101_trial --steps 125 --output data/deployment/dry_001
open data/deployment/dry_001/{wrist,external}_actor.png
```

This run sends **zero policy position commands**. Support the arm while it connects. The LeRobot driver briefly disables and re-enables torque while configuring the servos.

Check that the runner prints `Policy step 800,000` at startup. In `data/deployment/dry_001/session.json`, check that `status` is `completed`, `commands_sent` is `0`, and `read_hz` is close to **25 Hz**. Before the motion test, confirm that `initial_measured` is close to the start pose and that the two previews show the correct cameras.

## 4. Run the first motion test for one second

```bash
so101_trial --execute --steps 25 --output data/deployment/motion_001
```

Watch the **direction of the initial motion and the clearance above the table**. The runner enforces joint velocity and acceleration limits. Forward-kinematics (FK) collision checking is disabled. Pressing `Ctrl+C` stops further commands and leaves servo torque enabled. For the first trial, keep the motor power switch within reach.

## 5. Restore the starting pose and run a full episode

```bash
so101_trial --execute --steps 250 --output data/deployment/trial_001
```

A full episode lasts up to **250 steps, or 10 seconds**. On hardware, the operator records a successful placement when **the arm has lifted the cube, the entire cube rests on the tabletop inside the frame, and it has stopped moving with the gripper clear**. You can press `Ctrl+C` at that point to end the trial. For each subsequent trial, reset the arm and cube and use a new output directory such as `trial_002`.
