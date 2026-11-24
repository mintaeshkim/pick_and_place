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

The automatic device-discovery examples below target macOS. For this Windows lab
PC, use explicit camera/port IDs and `lab_follower_20261116` as described in
[DEPLOY.md](DEPLOY.md); the default `my_follower` ID is for the other setup.

The default is the **870k RGB actor (97/100 simulated placements)**. Use the commands below from the repo root in the activated `so101` Conda environment. No shell functions, camera index, output folder or calibration environment variable are needed on the lab Mac.

```bash
conda activate so101
python deploy.py devices  # Optional: show today's macOS camera IDs without opening the cameras or arm
```

**Prepare the scene.** Connect follower USB and motor power, the Innomaker wrist camera (640×360) and external RealSense D435i (640×480), both at 30 fps. Close teleop and other camera apps. Put the green frame about 24 cm in front of the base and the red 14 g cube on the table outside it. Keep the empty gripper stationary, the path to home clear, and hands and loose cables out of reach. Support the arm during connection: the driver briefly cycles torque even in read-only mode.

**First use, or after changing a camera, policy or mount:** run these **separately**. On this Mac the RealSense SDK needs `sudo`; use the active Conda interpreter as shown. If USB access works without sudo, plain `python deploy.py …` is enough.

```bash
sudo "$CONDA_PREFIX/bin/python" deploy.py check
```

This sends **zero position targets**. It prints the resolved IDs, actual camera FPS, frame ages and PASS or an error. The saved `check/wrist_actor.png` should look toward the jaws; `check/external_actor.png` should show the cube and frame together. Compare once after a setup change:

![Wrist (left) and external (right) views at the simulated start pose](data/deployment/sim_home_wrist_external.png)

```bash
sudo "$CONDA_PREFIX/bin/python" deploy.py test --execute
```

This runs a fresh read-only check, homes, then moves under the policy for **1 second (25 steps)** and stops. Watch for contact with the table or frame; it does **not** continue into a full trial automatically.

**Normal trial:** reset the cube, clear the workspace and run just this command:

```bash
sudo "$CONDA_PREFIX/bin/python" deploy.py run --execute
```

It checks both streams and the follower again, homes, then runs one episode (**10 seconds / 250 policy steps** for the shipped actors). Success is judged by eye; hardware does not stop early on placement. There is **no collision avoidance**. Keep the power switch accessible. Ctrl+C stops new targets but retains torque; support the arm before cutting power.

<details>
<summary>Device selection, checks and troubleshooting</summary>

- Run `python deploy.py devices` on macOS to see the current OpenCV IDs **without opening cameras or connecting the arm**. Every stage finds the wrist by its exact name (`Innomaker-U20CAM-1080p-S1`), not a remembered 0 or 1. The external camera is pinned to SDK serial `231522073036`, and the calibrated `my_follower` to USB adapter serial `5B61032948`. A missing or ambiguous match stops the run. Wrist auto-detection uses Apple's Swift command-line tools.
- A motion stage must first pass 125 read-only ticks at 24–26 Hz. **Each** camera must deliver at least 25 fresh frames/s, supply a new frame on at least 90% of ticks, and stay within the 100 ms host-arrival age limit. The check and motion within one command share the same open devices. A stale frame, robot read error or missed 40 ms deadline stops commands. There is no automatic motion retry.
- Home is `[0, −43, 38, 55, 0]°`, gripper `30/100`. A joint more than 45° from home is refused; reposition roughly nearer in free space, never override the limit. The policy starts only after five readings within 3° per arm joint and 5 gripper units. For a home-only preview use `python deploy.py --home-only`; add `--execute` only on a clear path.
- Every stage that captures data gets a **new** `runs/hardware/<UTC timestamp>_<stage>/`. The path is printed at startup. See `result.json` for the outcome or failed phase, `check/` for previews and the dry log, and `motion/` for homing, targets and feedback. After motion, the terminal also reports each target's error at the **next** joint read (degrees; gripper in 0–100 units). This measures tracking, not grasp success. `--output` must be new; session directories belong to the invoking user even under sudo.
- Other policy: append `--policy data/deployment/visual_actor_820000_placement92pct.pt` or a trusted exported RGB/RGB-D actor. A depth-enabled actor requests aligned depth **only** from the external RealSense. For a different rig use the appropriate `--port`, `--robot-id`, `--external realsense:SERIAL` and/or a **verified** `--wrist uvc:INDEX` (also for non-macOS wrists). Never substitute the FaceTime or external view for the wrist.
- One-time hardware setup: install `python -m pip install -e '.[hardware]'` and the [RealSense Python binding](https://github.com/realsenseai/librealsense/tree/master/wrappers/python) in the same environment. If the arm has not been calibrated, use `lerobot-calibrate --robot.type=so101_follower --robot.port=YOUR_PORT --robot.id=my_follower`. Deployment reads the existing matching calibration; it never recalibrates the arm. If streaming or serial feedback fails, check power/USB and camera access, then repeat `check` before motion.

</details>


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
