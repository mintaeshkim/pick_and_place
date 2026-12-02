# SO-101 Pick and Place

An SO-101 learns to lift a red LEGO cube and leave it inside a green frame. In MuJoCo, goal-conditioned RLPD learns from demonstrations and its own attempts. A state policy teaches the RGB actor during training; deployment needs only two RGB views and joint/command feedback.

## Try a pretrained RGB policy in simulation

All three actors run on CPU. No robot or training is needed. These scores use the original **lift then place** rule on the same 100 MuJoCo seeds (1,000,000–1,000,099), not the new ordered task or hardware. The 650k policy uses the [six-axis SysID actuator model](task/assets/robotstudio_so101/so101_sysid_40ms.xml); the other two use the original actuator model.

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

**Horizontal grasp: 100 verified demos → state GC-RLPD (1M) → RGB GC-RLPD (3M).** The policy controls four arm joints and the gripper. In both stages the controller sets the wrist roll target to the bounded pan target minus 90°. The visual actor uses two RGB views; its critic uses simulator state, goal and action only. The pipeline prepares demo views during state training and automatically freezes the completed state run's best actor as teacher.

```bash
python train.py pipeline --controlled-placement --exclude-far --data-dir data/horizontal-linked-three-side-demos --run-root runs/horizontal-linked
```

The five-action dataset is included. To reproduce it from the certified six-action demos, run `python -m demos.linked --source data/horizontal-retreat-three-side-demos/demos.npz --output runs/replayed-horizontal-demos` with a new output directory. Both datasets have 40 starts on each side and 20 between the base and the frame; training and evaluation also exclude starts beyond the frame.

The **earlier independent-roll baseline** still runs unchanged (six actions, state 1M → RGB 2M):

```bash
python train.py pipeline --controlled-placement --exclude-far --run-root runs/three-side
```

Already have a compatible state teacher? Reuse the existing RGB cache (or prepare it once) and start a fresh RGB actor:

```bash
python train.py demos --controlled-placement --data-dir data/three-side-controlled-demos
python train.py rgb --controlled-placement --data-dir data/three-side-controlled-demos --teacher /path/to/exported-state-actor.pt --run-root runs/rgb-from-teacher
```

The actor uses wrist/external RGB, joint feedback and two command targets. By default the green frame in the RGB image specifies the goal. As in the published 95% RGB policy, the SAC actor loss and teacher action MSE train the CNN and action head together. Only the critic and frozen teacher see simulator state and goal XYZ. The teacher labels the online half of the minibatch with fixed weight 1.0; it is not needed for evaluation or deployment.

To compare critic inputs, repeat the same `train.py rgb --controlled-placement` command with `--critic-rgb-features` and a fresh `--run-root`. The critic also reads the actor's two 64-value RGB features; its TD loss cannot update the CNN. The actor and its training losses stay the same. Use `python eval.py --compare runs/baseline/rgb runs/ablation/rgb` to compare lift and placement at matching transition counts.

To test finger contact on top of that critic, add `--critic-finger-contacts` and use another fresh run directory. Only the critic sees whether each finger touches the cube. The 100 cached demos are replayed to verify contact labels against the original trajectories; no new RGB or real-robot inputs are needed.

To test an extra goal cue, add `--external-goal-mask` to the same RGB command and use a fresh run directory. It adds a binary image of the frame opening to the **external view only**. The wrist input, state critic and teacher are unchanged. The real robot would also need an aligned external mask.

```bash
python train.py rgb --controlled-placement --external-goal-mask --teacher /path/to/exported-state-actor.pt --run-root runs/rgb-mask
python eval.py --compare runs/rgb-from-teacher/rgb runs/rgb-mask/rgb
```

State and RGB use 8 environments, UTD 1, γ=0.98, 40 ms command delay, 50:50 demo/online sampling, and mass/friction and actuator DR. RGB adds visual DR. Evaluation uses the same 100 seeds (1,000,000–1,000,099): `python eval.py --checkpoint runs/asymmetric/rgb/best_checkpoint.pt`.

**What counts:** after a bilateral lift, the first release must be wholly over the opening, cube bottom ≤10 mm above the table. First table contact must be inside, within 3 mm horizontally of release, by 10 s. Then the whole cube must stay inside, on the table, untouched by the gripper and moving ≤10 mm/s for 0.5 continuous seconds. There are no stage rewards.

**Time limit:** the policy gets the same 250 actions at 25 Hz. After the last action, an already-started hold may be verified until 10.5 s; no extra action or replay row is created. Success and a bad first drop are terminal. A bad drop still costs the discounted remaining unsuccessful steps. An ordinary timeout is a **truncation**: the critic bootstraps from the observation immediately after action 250, never a passive or reset frame. Resuming an older run preserves its original timeout rule.

For the earlier comparison, add `--direct --controlled-placement` to train a masked pixel critic and TD-only encoder. In that comparison, `rgb` without a teacher trains independently, and `pipeline` trains with one. The deployment runner does not supply a goal mask.

### Earlier teacher and ordered-task experiments

Without either `--controlled-placement` or `--direct`, the historical state, RGB and RGB-D runs train **one policy** to pass three gates in order. The simulator checks the gates; it does not choose actions, block early closing or give intermediate rewards. By default the policy does not see the phase.

| Stage | What counts |
|---|---|
| Align | With the cube on the table outside the frame, keep the jaws open (command and feedback ≥50/100). Point down within 20°, center the cube between the tips with ≤15 mm horizontal error, and move sideways at ≤50 mm/s for two consecutive 25 Hz ticks. |
| Pick | Issue the close command (opening target <50/100) while still centered and within 15 mm of the cube center's height. Both fingers must make contact near the table, then hold the cube with its bottom above the 19 mm rim for two ticks. |
| Carry and place | Carry the airborne cube at least to the outer rim while holding it. To finish, the whole cube must be inside the opening, touching the table, moving at ≤10 mm/s and free of gripper contact. Losing the grasp before the rim or dropping the cube outside requires a new alignment and pick. |

The [100 ordered demos](data/ordered-demos/demos.npz) all pass on a fresh nominal SysID replay: 25 each between the base and frame, beyond the frame, and on either side. The expert waits for the **actual open jaws** to settle around the cube, holds all five arm targets fixed while closing, and waits for two-finger contact before lifting. [Per-seed checks and measured tool-center (TCP) drift](data/ordered-demos/demos.collection.json).

The [clearance demos](data/clearance-demos/demos.npz) use the same 100 resets. The new expert descends beside the cube, brings the fixed pad close at grasp height, then closes gradually with the arm targets held still. A demo is accepted only if neither finger touches the cube before closing (including the command delay), and the cube slides at most 5 mm while closing, checked at 200 Hz. These are **demo quality checks**, not RL gates. [Per-seed measurements](data/clearance-demos/demos.collection.json). Existing training still defaults to the original ordered set.

Check the saved actions on CPU, without rendering or training. To recollect instead, use a **new** directory:

```bash
python train.py check-demos
python train.py collect-demos --data-dir data/my-new-demos
```

For comparison, the [old commands](data/sysid-40ms/demos.npz) on the same 100 resets produced **42 aligned → 21 grasped → 20 lifted → 20 carried → 19 placed** under these gates. Audit those separately with `python train.py check-demos --data-dir data/sysid-40ms`. Add `--report runs/demo_audit.json` to either check for a new per-seed report.

The default training data is `data/ordered-demos`. On a CUDA GPU, start the complete RGB pipeline in a fresh run directory:

```bash
python train.py pipeline --run-root runs/ordered-1m-2m
```

To test whether knowing the current phase helps, run only the state stage in a separate directory:

```bash
python train.py state --observe-phase --run-root runs/state-phase
```

This appends one of three indicators (align, pick, carry/place) to the state actor and critic inputs. The same saved actions are replayed to label the demos, without changing their file. Rewards, DR, evaluation seeds and the default visual pipeline stay unchanged.

This trains the state teacher for **1M transitions** while preparing the two-camera demo cache. After both succeed, it freezes the best state teacher and starts a fresh **RGB policy for 2M transitions**. Logs are `state.log`, `demos.log`, and `rgb.log` in the run directory. To run stages separately, use `python train.py state`, `python train.py demos`, and `python train.py rgb`. RGB-D is a separate optional 1M stage (`python train.py rgbd`); only the external view adds depth.

New renders use the `white-lego-v5` [wrist camera profile](task/assets/wrist_camera.xml): only the angle changed from v4. The lens position, field of view, external camera and **visual** DR ranges are unchanged. Published 650k/870k actors are still evaluated with their original XML, v3 cameras and relative gain DR (±20%); their published scores do not measure this new recipe.

Inside the chosen run directory (default `runs/final`), the best state teacher is `state/teacher.pt` and the deployable actor is `rgb/policy.pt` or `rgbd/policy.pt`. Best means highest placement rate, then highest lift rate. When both reach 100/100, the newest perfect checkpoint wins. Other exact ties keep the previous best.

```bash
python eval.py                                           # Evaluate the best trained RGB checkpoint
python eval.py --compare runs/final/rgb runs/final/rgbd  # Compare logs if you trained both
```

<details>
<summary>Training settings and options</summary>

Both stages use 8 environments, one update per transition after warmup (UTD 1), 50:50 demo/online batches, and **25 Hz with fixed 40 ms command delay** on every axis. From the first reset, mass and friction vary, and each actuator independently draws uniform **absolute** MuJoCo gains:

| Actuators | Kp | Kd (`kv`) |
|---|---:|---:|
| Five arm joints | 10–25 | 0.25–2.5 |
| Gripper | 20–50 | 1.5–3.5 |

The nominal elbow Kd is **4.73** in the XML and in demo replay. It is intentionally outside the shared arm DR interval; it is not clipped in the XML. Visual training also varies cameras, lighting and colors; its teacher weight is 1.0. These settings do not change hardware servo registers.

Use `--resume` to continue an interrupted stage, `--run-root` for a new experiment, or `--teacher` to select a different state teacher. See [config.py](config.py) for defaults and [rl/loop.py](rl/loop.py) for the training loop.

</details>

## Deploy on a real SO-101

**Horizontal grasp (5 actions).** [2.91M state-only critic RGB actor](data/deployment/visual_actor_horizontal_critic_state_only_2910000_placement85pct.pt) — best of the 3M run: 98/100 lifts and 85/100 controlled placements on the fixed simulation seeds 1,000,000–1,000,099 (not a hardware score). The trained actor alone runs on the Mac. Its wrist-roll target follows the bounded shoulder-pan target minus 90°; home is `[0, −43, 38, 55, −90]°`, gripper `30/100`. Other published actors retain their original home.

For the calibrated lab arm, start with an empty gripper near this **horizontal** home, a clear path and the stop switch within reach. If moving from the old 0° wrist home, use supervised teleoperation to get close first; never force a powered joint or bypass the 45° homing guard. Connect both cameras and the follower, then run one command at a time:

```bash
conda activate so101
so101_actor=data/deployment/visual_actor_horizontal_critic_state_only_2910000_placement85pct.pt
python deploy.py devices
sudo "$CONDA_PREFIX/bin/python" deploy.py --home-only --policy "$so101_actor"           # preview only
sudo "$CONDA_PREFIX/bin/python" deploy.py --home-only --policy "$so101_actor" --execute  # after checking the preview
sudo "$CONDA_PREFIX/bin/python" deploy.py check --policy "$so101_actor"                 # no policy motion
sudo "$CONDA_PREFIX/bin/python" deploy.py test --policy "$so101_actor" --execute        # 1 second
sudo "$CONDA_PREFIX/bin/python" deploy.py run --policy "$so101_actor" --execute         # 10 seconds
```

After homing, place the red cube beside the green frame and clear your hands. Only proceed after the check passes with the correct wrist/external views, then after the 1-second test moves freely. There is no collision checking.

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

**If the arm misses the cube: record one 2-second grasp instead of a full trial.** After a clean 1-second test, leave both cameras fixed, return the cube and frame to their marked positions, and clear the homing path. This repeats the same preflight and homing, then sends at most 50 policy commands. Ctrl+C stops new targets; it does not release the holding torque.

```bash
sudo "$CONDA_PREFIX/bin/python" deploy.py diagnose --execute --policy data/deployment/visual_actor_650000_placement95pct.pt
```

Open `motion/diagnose.mp4` in the printed session directory. Left is wrist, right is external: the same cropped RGB views used by the policy, with tick time, measured joints and the targets actually sent. **Was the cube between the jaws when closing began, and did it stay there as they closed?** The measured opening is **before** that tick's send (0 = closed, 100 = open), not its response. For a closer look, `motion/frames.npz` contains lossless native RGB (`wrist[i]`, `external[i]`, `step[i]`); `i` matches `diagnostic_frame` in `motion/steps.jsonl`, including per-camera frame IDs and arrival times. The views are paired by policy tick, not synchronized exposure. Media is saved after disconnect; an interrupted trial keeps the captured prefix without retrying motion.

**6. Run a 10-second trial.** After a clean short test, reset the cube, clear the path and run this separately. On an unchanged, tested setup this is the only command needed for each subsequent trial:

```bash
sudo "$CONDA_PREFIX/bin/python" deploy.py run --execute --policy data/deployment/visual_actor_650000_placement95pct.pt
```

Every trial rechecks the cameras and follower and homes automatically. It runs for 250 policy steps; judge placement by eye, since hardware does **not** stop early on success. There is **no collision avoidance**. Ctrl+C stops new targets but retains torque; support the arm before cutting power.

<details>
<summary>Device selection, checks and troubleshooting</summary>

- `devices` shows only the wrist and RealSense, with their actual macOS indices (which can change). The built-in Mac camera is hidden and cannot be opened by this runner, even with a manual index. Device lookup uses built-in macOS tools: no Swift or Xcode setup. The wrist is selected by its exact USB name (`Innomaker-U20CAM-1080p-S1`), the external by RealSense **SDK serial** `231522073036` (not its UVC index), and the follower by USB serial `5B61032948`. An absent or ambiguous wrist stops deployment; no other camera is substituted.
- A motion stage must first pass 125 read-only ticks at 24–26 Hz. **Each** camera must deliver at least 25 fresh frames/s, supply a new frame on at least 90% of ticks, and stay within the 100 ms host-arrival age limit. The check and motion within one command share the same open devices. A stale frame, robot read error or missed 40 ms deadline stops commands. There is no automatic motion retry.
- Home depends on the policy: wrist roll is −90° for horizontal grasp and 0° for the older independent-roll actors. A joint more than 45° from home is refused; reposition roughly nearer in free space, never override the limit. The policy starts only after five readings within 3° per arm joint and 5 gripper units. Always pass the same `--policy` to home-only and to motion.
- Every stage that captures data gets a **new** `runs/hardware/<UTC timestamp>_<stage>/`. The path is printed at startup. See `result.json` for the outcome or failed phase, `check/` for previews and the dry log, and `motion/` for homing, targets and feedback. After motion, the terminal also reports each target's error at the **next** joint read (degrees; gripper in 0–100 units). This measures tracking, not grasp success. `--output` must be new; session directories belong to the invoking user even under sudo.
- To switch policies, use the same trusted `--policy` path in `check`, `test`, `diagnose` and `run`. A depth-enabled actor requests aligned depth **only** from the external RealSense; the diagnostic video records RGB. For a different rig use the appropriate `--port`, `--robot-id`, `--external realsense:SERIAL` and/or a **verified** `--wrist uvc:INDEX` (also for non-macOS wrists). Never substitute the FaceTime or external view for the wrist. If streaming or feedback fails, fix the connection and repeat `check` before motion.

</details>

## Identify the servos (optional, no cameras)

Step 3 above measures 12 signed trials per axis: fit ±5° and ±2°, validate on unseen ±3.5° (gripper: ±16, ±8, ±12 opening units). Commands run at 25 Hz with feedback up to 100 Hz. Weak but safe responses are logged; a stall, unsafe return, or communication fault stops motion. After correcting a fault, preview the remaining trials with `python sysid.py --resume runs/sysid/SESSION`; add `--execute` only with empty jaws and a clear path. It rechecks the rig and homes before continuing. To refit completed data offline, use `python sysid.py --analyze runs/sysid/SESSION`.

The output includes encoder/command timestamps, held-out plots, `report.json`, and `candidate.json`. For our one-tick **40 ms** queue, read `recommended_at_nominal_delay`. Measured response time is not the same as communication delay. Fitting never writes firmware or edits XML.

**Measure wide gripper strokes only.** Remove the cube and frame, empty the jaws, clear the full homing path and keep the power switch within reach. No cameras or sudo. Preview first; only the second command moves the arm:

```bash
python sysid.py --gripper-speed
python sysid.py --gripper-speed --execute --output runs/sysid/gripper_speed_001
```

After homing, the five arm targets stay fixed. In about 25 s the gripper alternates two sweeps, three times each (0 = closed, 100 = open): fit on **30 → 90 → 10 → 30**, validate on **30 → 80 → 20 → 30**. The fit uses the actual sent commands and encoder readings to estimate separate opening and closing **target rates**. The six-axis SysID gains and 40 ms delay stay fixed. See `fit/gripper_speed.png` for the measured and simulated traces and `fit/report.json` for held-out error and 10–90% travel times. This measures unloaded speed, not grasp force.

**Compare the frozen 650k actor in simulation** after the fit:

```bash
python eval.py --policy data/deployment/visual_actor_650000_placement95pct.pt \
  --gripper-speed-ab runs/sysid/gripper_speed_001/fit/candidate.json \
  --output runs/eval_650k_gripper_speed_ab_001
```

A is the unmodified SysID model; B changes only how fast the gripper target can move **after** the same 40 ms queue. Both use the same 100 evaluation seeds (1000000–1000099) and the same DR draws. `comparison.json` reports lift and placement rates and how many seeds succeed only in A or only in B. A fit is recommended only if opening and closing each reduce held-out error by at least 10%; an unidentifiable or poor-quality fit blocks the comparison. No XML, checkpoint or hardware settings are overwritten.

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

The archived [collection record](data/sysid-40ms/demos.collection.json) belongs to the **old** placement rule. The ordered collector takes only the reset seeds from that archive if it is present. It generates new commands directly on the SysID arm. It publishes the dataset only after independent replay verifies the four-side quotas, stage order, stationary arm targets through grasp, and the recorded transitions. No hardware or learned policy is involved.

</details>
