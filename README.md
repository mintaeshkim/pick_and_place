# SO-101 Pick and Place

An SO-101 learns to lift a red LEGO cube and leave it inside a green frame. In MuJoCo, it learns from demonstrations and its own attempts using goal-conditioned RLPD. A teacher sees the simulator state; the policy it teaches runs on the real arm using two cameras, joint feedback and recent commands. No cube coordinates are needed on the robot.

## Try a pretrained RGB policy in simulation

All three actors run on CPU. No robot or training is needed. Scores are from the same 100 MuJoCo evaluation seeds (1,000,000–1,000,099), not from hardware. The 650k policy uses the [six-axis SysID actuator model](task/assets/robotstudio_so101/so101_sysid_40ms.xml); the other two use the original actuator model.

| RGB policy | State teacher | Lift | Placement |
|---|---:|---:|---:|
| [870k · pre-refactor · 97% placement](data/deployment/visual_actor_870000_placement97pct.pt) | 215k | 97/100 | 97/100 |
| [820k · post-refactor · 92% placement](data/deployment/visual_actor_820000_placement92pct.pt) | 350k | 95/100 | 92/100 |
| [650k · SysID · 95% placement](data/deployment/visual_actor_650000_placement95pct.pt) | 495k | 97/100 | 95/100 |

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
python eval.py --policy data/deployment/visual_actor_650000_placement95pct.pt --output runs/eval_650k_sysid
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

The best state teacher is saved to `runs/final/state/teacher.pt`. The policy to deploy is `runs/final/rgb/policy.pt` or `runs/final/rgbd/policy.pt`. Best means highest placement rate, then highest lift rate. When both reach 100/100, the newest perfect checkpoint wins. Other exact ties keep the previous best.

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

For the existing Windows lab PC, keep the working `lerobot` environment and use
explicit `--port COM10 --robot-id lab_follower_20261116 --wrist uvc:3
--external realsense:231522073036`. The automatic camera-discovery examples below
target macOS; do not substitute the other setup's `my_follower` calibration.
See [DEPLOY.md](DEPLOY.md) for Windows commands and current calibration locations.

First use: **set up → calibrate → measure the servos → check the two views → 1-second test → 10-second trial**. If this same arm is already calibrated and its six servos have been measured, start at step 4. The examples explicitly select the **650k SysID RGB policy**; omitting `--policy` selects the original **870k** policy.

**1. Set up the computer and follower (once).** From the repo root, run `conda env create -f environment.yml` only if the `so101` environment does not exist. Activate it in each new terminal. Install the hardware/SysID dependencies and the [RealSense Python binding](https://github.com/realsenseai/librealsense/tree/master/wrappers/python) in that same environment; skip installation if already working.

```bash
conda activate so101
python -m pip install -e '.[hardware,sysid]'
python -c "import pyrealsense2 as rs; print(rs.pipeline)"
```

Secure the base, connect the follower's USB and motor power, and leave the jaws empty. For a kit with **unconfigured motors only**, follow [LeRobot's one-motor-at-a-time ID and baud-rate setup](https://huggingface.co/docs/lerobot/en/so101#configure-the-motors) before calibration. Do not reprogram a working arm. No leader arm is needed.

**2. Calibrate the follower (once per arm).** Use `lerobot-find-port` if the port is unknown. The example below is **this lab's arm**. For a different arm, use its actual port and a distinct robot ID; pass the same `--port` and `--robot-id` to SysID and deployment.

```bash
lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/cu.usbmodem5B610329481 --robot.id=my_follower
```

Follow the [calibration prompts and video](https://huggingface.co/docs/lerobot/en/so101#calibrate): set the middle pose, then move the prompted joints by hand through their ranges without forcing the stops. Skip if the same arm still has its matching calibration; SysID and deployment check it at connection. If they report a mismatch, verify the port and arm ID before recalibrating. Do not borrow another arm's calibration.

**3. Measure the six servos (once per mechanical/drive setup; no cameras).** Remove the cube and frame. Start with the empty arm stationary and near home; homing does not check for collisions. Keep the path clear and the power switch within reach. Support the arm during connection, then clear your hands before motion. Preview the plan without opening devices:

```bash
python sysid.py --joints all
```

When the path is clear, run the measurement separately:

```bash
python sysid.py --joints all --execute
```

This homes, measures all six axes one at a time, then fits and validates their unloaded responses. Review the held-out plots, `fit/report.json` and `fit/candidate.json` in the printed session directory. Skip if you have already reviewed measurements for this same setup; revisit after a servo, linkage or driver-setting change, or unexplained tracking errors. The fitted gains describe **MuJoCo**: they are not written to the physical servos, XML, or frozen policy.

**4. Check the cameras and the selected policy (no position targets).** Connect the Innomaker wrist camera (640×360 RGB) and external D435i (640×480 RGB), both at 30 fps. Start with the external lens about 42 cm above the table. Put the green frame about 24 cm in front of the base and the red 14 g cube outside it, clear of the homing path. Close teleop and other camera apps. This policy needs neither depth nor checkerboard calibration.

```bash
python deploy.py devices
sudo "$CONDA_PREFIX/bin/python" deploy.py check --policy data/deployment/visual_actor_650000_placement95pct.pt
```

On the lab Mac, `sudo` is for RealSense USB access; omit it if your account can open the camera. Support the arm during connection even for a read-only check: the driver briefly cycles torque. Proceed only on **PASS**, with `check/wrist_actor.png` facing the jaws and `check/external_actor.png` showing the cube and frame together. Compare the views at the start pose:

![Wrist (left) and external (right) views at the simulated start pose](data/deployment/sim_home_wrist_external.png)

**5. Run a supervised 1-second test.** With empty jaws, a clear path and the power switch within reach, run:

```bash
sudo "$CONDA_PREFIX/bin/python" deploy.py test --execute --policy data/deployment/visual_actor_650000_placement95pct.pt
```

It repeats the read-only check, homes, runs 25 policy steps, then stops. Do not advance if the arm hits the table or frame, stalls, or swings unexpectedly. Repeat steps 4–5 after changing the policy, camera pose or arm setup.

**6. Run a 10-second trial.** After a clean short test, reset the cube, clear the path and run this separately. On an unchanged, tested setup this is the only command needed for each subsequent trial:

```bash
sudo "$CONDA_PREFIX/bin/python" deploy.py run --execute --policy data/deployment/visual_actor_650000_placement95pct.pt
```

Every trial rechecks the cameras and follower and homes automatically. It runs for 250 policy steps; judge placement by eye, since hardware does **not** stop early on success. There is **no collision avoidance**. Ctrl+C stops new targets but retains torque; support the arm before cutting power.

<details>
<summary>Device selection, checks and troubleshooting</summary>

- `devices` shows only the wrist and RealSense, with their actual macOS indices (which can change). The built-in Mac camera is hidden and cannot be opened by this runner, even with a manual index. Device lookup uses built-in macOS tools: no Swift or Xcode setup. The wrist is selected by its exact USB name (`Innomaker-U20CAM-1080p-S1`), the external by RealSense **SDK serial** `231522073036` (not its UVC index), and the follower by USB serial `5B61032948`. An absent or ambiguous wrist stops deployment; no other camera is substituted.
- A motion stage must first pass 125 read-only ticks at 24–26 Hz. **Each** camera must deliver at least 25 fresh frames/s, supply a new frame on at least 90% of ticks, and stay within the 100 ms host-arrival age limit. The check and motion within one command share the same open devices. A stale frame, robot read error or missed 40 ms deadline stops commands. There is no automatic motion retry.
- Home is `[0, −43, 38, 55, 0]°`, gripper `30/100`. A joint more than 45° from home is refused; reposition roughly nearer in free space, never override the limit. The policy starts only after five readings within 3° per arm joint and 5 gripper units. For a home-only preview use `python deploy.py --home-only`; add `--execute` only on a clear path.
- Every stage that captures data gets a **new** `runs/hardware/<UTC timestamp>_<stage>/`. The path is printed at startup. See `result.json` for the outcome or failed phase, `check/` for previews and the dry log, and `motion/` for homing, targets and feedback. After motion, the terminal also reports each target's error at the **next** joint read (degrees; gripper in 0–100 units). This measures tracking, not grasp success. `--output` must be new; session directories belong to the invoking user even under sudo.
- To switch policies, use the same trusted `--policy` path in `check`, `test` and `run`. A depth-enabled actor requests aligned depth **only** from the external RealSense. For a different rig use the appropriate `--port`, `--robot-id`, `--external realsense:SERIAL` and/or a **verified** `--wrist uvc:INDEX` (also for non-macOS wrists). Never substitute the FaceTime or external view for the wrist. If streaming or feedback fails, fix the connection and repeat `check` before motion.

</details>

## Identify the servos (optional, no cameras)

Step 3 above measures 12 signed trials per axis: fit ±5° and ±2°, validate on unseen ±3.5° (gripper: ±16, ±8, ±12 opening units). Commands run at 25 Hz with feedback up to 100 Hz. Weak but safe responses are logged; a stall, unsafe return, or communication fault stops motion. After correcting a fault, preview the remaining trials with `python sysid.py --resume runs/sysid/SESSION`; add `--execute` only with empty jaws and a clear path. It rechecks the rig and homes before continuing. To refit completed data offline, use `python sysid.py --analyze runs/sysid/SESSION`.

The output includes encoder/command timestamps, held-out plots, `report.json`, and `candidate.json`. For our one-tick **40 ms** queue, read `recommended_at_nominal_delay`. Measured response time is not the same as communication delay. Fitting never writes firmware or edits XML.

<details>
<summary>Validated six-axis profile and training with it</summary>

The [SysID model](task/assets/robotstudio_so101/so101_sysid_40ms.xml) changes only six position-actuator gain pairs. The [original 250/5 model](task/assets/robotstudio_so101/so101.xml) remains the default for older demos and policies. The table compares measured and simulated encoder positions on four held-out, unloaded trials per axis, with **all six** gains active and the same 40 ms delay. It is not a test of grip force or loaded accuracy.

| Axis | Kp | Kd (MuJoCo `kv`) | Held-out RMSE: 250/5 → SysID |
|---|---:|---:|---:|
| Shoulder pan | 12.77 | 0.42 | 0.488° → 0.334° |
| Shoulder lift | 16.68 | 1.49 | 0.921° → 0.451° |
| Elbow flex | 16.78 | 4.73 | 1.791° → 0.615° |
| Wrist flex | 13.04 | 0.49 | 0.605° → 0.331° |
| Wrist roll | 12.11 | 0.25 | 0.389° → 0.218° |
| Gripper | 37.84 | 2.32 | 0.941 → 0.276 (0–100 units) |

Starting with the original 100 demos, replay the recorded actions, retarget missed placements on the same resets, and verify every saved trajectory. The new dataset selects its XML automatically; use new output directories.

```bash
python -m demos.retarget --source data/so101-dr-from-scratch/demos.npz --output data/sysid-40ms
python train.py state --data-dir data/sysid-40ms --run-root runs/sysid-40ms
```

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
