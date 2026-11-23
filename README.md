# SO-101 Pick and Place

An SO-101 learns to lift a red LEGO cube and leave it inside a green frame. In MuJoCo, it learns from demonstrations and its own attempts using goal-conditioned RLPD. A teacher sees the simulator state; the policy it teaches runs on the real arm using two cameras, joint feedback and recent commands. No cube coordinates are needed on the robot.

## Try a pretrained RGB policy in simulation

Both actors run on CPU. No robot or training is needed. These are the best checkpoints from two runs, scored on the same 100 MuJoCo evaluation seeds (1,000,000–1,000,099), not on hardware.

| RGB policy | State teacher | Lift | Placement |
|---|---:|---:|---:|
| [870k · pre-refactor · 97% placement](data/deployment/visual_actor_870000_placement97pct.pt) | 215k | 97/100 | 97/100 |
| [820k · post-refactor · 92% placement](data/deployment/visual_actor_820000_placement92pct.pt) | 350k | 95/100 | 92/100 |

With Conda installed:

```bash
git clone https://github.com/mintaeshkim/pick_and_place.git
cd pick_and_place
conda env create -f environment.yml
conda activate so101
```

From the repo root, choose a policy to evaluate. On a headless NVIDIA server, set `export MUJOCO_GL=egl` first.

```bash
python eval.py --policy data/deployment/visual_actor_870000_placement97pct.pt --output runs/eval_870k
python eval.py --policy data/deployment/visual_actor_820000_placement92pct.pt --output runs/eval_820k
```

Open `evaluation.json` in the output directory for lift and placement rates. To save both camera views of one episode, add `--record-seeds 1000000` (requires FFmpeg). Choose a new output directory for each evaluation.

## Train your own policy

On a CUDA GPU, run these in order:

```bash
python train.py demos   # Collect 100 successful demos and render the camera views
python train.py state   # Train the state teacher for 500k transitions
python train.py rgb     # Train the two-camera RGB policy for 1M transitions
```

For RGB-D, replace the last command with `python train.py rgbd`. It uses the same demos and teacher; only the external camera adds depth. The demos cover all four sides of the frame and are cached in `data/so101-dr-from-scratch/`.

The best state teacher is saved to `runs/final/state/teacher.pt`. The policy to deploy is `runs/final/rgb/policy.pt` or `runs/final/rgbd/policy.pt`. Best means highest placement rate, then highest lift rate on ties.

```bash
python eval.py                                           # Evaluate the best trained RGB checkpoint
python eval.py --compare runs/final/rgb runs/final/rgbd  # Compare logs if you trained both
```

<details>
<summary>Training settings and options</summary>

Both stages use 8 environments, one update per transition after warmup (UTD 1), and batches split evenly between demos and online experience. Mass, friction and actuator gains vary from the start. Visual training also varies the cameras, lighting and colors; its teacher weight is fixed at 1.0. The control rate is 25 Hz with a 40 ms simulated command delay.

Use `--resume` to continue an interrupted stage, `--run-root` for a new experiment, or `--teacher` to select a different state teacher. See [config.py](config.py) for defaults and [rl/loop.py](rl/loop.py) for the training loop.

</details>

## Deploy on a real SO-101

The example below uses the [original 800k RGB policy](data/deployment/visual_actor_800000.pt). To use either actor above or your own exported `policy.pt`, change `--policy` to its path on the robot computer. **Start each new policy or camera setup with a read-only check.**

### 1. Connect the arm and match the scene

Connect the follower’s USB and motor power, a wrist webcam (640×360) and an external RealSense D435i (640×480), both at 30 fps. Install the [RealSense Python binding](https://github.com/realsenseai/librealsense/tree/master/wrappers/python) (`pyrealsense2`) in the `so101` environment, then identify your devices:

```bash
python -m pip install -e '.[hardware]'
python -m serial.tools.list_ports -v                      # Follower port
lerobot-find-cameras opencv --output-dir runs/camera_ids  # Wrist camera index
python -m robot.check_camera --list                       # RealSense serial number
```

If this follower is not yet calibrated, run `lerobot-calibrate --robot.type=so101_follower --robot.port=YOUR_PORT --robot.id=my_follower` with its port. Use the same calibration ID below.

- **Arm:** Use teleoperation to set shoulder pan 0°, shoulder lift −43°, elbow flex 38°, wrist flex 55°, wrist roll 0°, and gripper opening 30/100. Exit teleoperation. The runner does not home the arm.
- **Table:** Center the frame about 24 cm in front of the base on a white tabletop. Place the 14 g cube about 9 cm to one side of the frame center. Match the views below: wrist left, external right.

![Simulated starting pose as seen by the wrist and external cameras](data/deployment/sim_home_wrist_external.png)

### 2. Run a five-second read-only check

Replace the port and camera IDs below with yours (on macOS, use the listed `/dev/cu.*` port). Paste the helper into your terminal. Support the arm when it connects: the driver briefly cycles torque even in read-only mode.

```bash
so101_trial() {
  python deploy.py --policy data/deployment/visual_actor_800000.pt \
    --port /dev/ttyACM0 --robot-id my_follower \
    --wrist uvc:0 --external realsense:YOUR_SERIAL "$@"
}

so101_trial --steps 125 --output runs/hardware/dry_001
```

Before enabling motion, check `runs/hardware/dry_001/`:

- `session.json`: status is `completed`, `commands_sent` is 0, `read_hz` is near 25, and `initial_measured` matches the start pose.
- `wrist_actor.png` and `external_actor.png`: the views are not swapped and the framing matches the reference.

### 3. Try one second of motion, then a full episode

**There is no collision check against the table or frame.** Joint speed and acceleration are limited. Watch the clearance and keep the motor power switch within reach. `Ctrl+C` stops new commands but leaves torque enabled; support the arm before cutting power.

```bash
so101_trial --execute --steps 25 --output runs/hardware/motion_001
```

If the arm moved in the expected direction without a collision, restore the starting pose and cube position, exit teleoperation, then run the 10-second episode:

```bash
so101_trial --execute --steps 250 --output runs/hardware/trial_001
```

Judge success by eye: the cube was lifted and now rests fully inside the frame, clear of the gripper (in simulation, the speed limit for success is 10 mm/s). Hardware does not stop automatically on success. Use a fresh output directory for every trial.


## Real-robot teleop data collection

Use the separate `lerobot` environment and the [teleop collection guide](teleop/README.md#teleop-data-collection)
for leader-follower recording, manual starting poses, per-episode Enter, resume,
and camera/joint/command/timestamp validation. The simulation training commands
below use the `so101` environment.

- `teleop/datasets/so101_eight_final_01`: eight RGB episodes, with corrected
  direction labels and documented starting-pose variation.
- `teleop/datasets/so101_rgbd_eight_01`: eight RGBD episodes with native and
  RGB-aligned lossless depth, camera calibration, and timing sidecars.
- `teleop/collect_depth.py`: record new RGBD demonstrations; see the
  [RGBD guide](teleop/README.md#rgbd-recorder-external-depth-plus-both-rgb-views)
  for camera-only checks, samples, full collection, and depth validation.
- `teleop/collect_homed.py`: optional both-arm homing before each episode;
  the normal manual-start recorder does not automatically home the arms.

RGBD media uses Git LFS. After cloning or pulling, run `git lfs install` and
`git lfs pull` to download the actual PNG/MP4 files. Send or keep the complete
dataset folder, including robot data, timing, notes, and camera calibration.
Real-robot LeRobot recordings require an adapter before use in the simulation
training pipeline below. Hardware calibration and physical camera-to-robot
alignment remain part of the lab setup.


For the existing Windows lab follower, calibrated IDs, ports and PowerShell deployment commands, see [DEPLOY.md](DEPLOY.md). Current arm calibration copies are in [teleop/calibration/](teleop/calibration/README.md).
