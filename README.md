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

## Identify the servos (optional, no cameras)

Use a calibrated follower with **empty jaws**. Remove the cube and frame, clear the entire homing path, support the arm during connection, and keep the power switch accessible. There is no collision checking; Ctrl+C stops new commands but leaves torque on.

```bash
python -m pip install -e '.[hardware,sysid]'    # Once, in the so101 environment
python sysid.py --joints all                   # Preview only: no devices or files opened
python sysid.py --joints all --execute         # Home, measure one axis at a time, disconnect, fit
```

Each axis gets 12 signed trials: fit ±5° and ±2°, validate on unseen ±3.5° (gripper: ±16, ±8, ±12 opening units). Commands run at 25 Hz with feedback up to 100 Hz. Weak but safe responses are logged; a stall, unsafe return, or communication fault stops motion. To resume, fix the cause and run `python sysid.py --resume runs/sysid/SESSION --execute`; it rechecks the rig and homes before measuring the unfinished trials. For a new offline fit, use `python sysid.py --analyze runs/sysid/SESSION`.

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
