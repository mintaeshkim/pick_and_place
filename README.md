# SO-101 Pick and Place

An SO-101 picks up a red **30 mm, 14 g LEGO cube** and places it inside a green frame. Fix the frame centre **20 cm inward from the robot-side table edge**, on the robot base centreline (MuJoCo x=176 mm, y=0). The frame does not translate or rotate; the tabletop stays at 0 mm. The cube starts beyond the frame, to its left, or to its right, never between the arm and the frame. The wrist starts at −90° and remains independently controllable.

Goal-conditioned RLPD learns from demonstrations and its own attempts. A state policy teaches the RGB actor during training; deployment needs only two RGB views and joint/command feedback.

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

The default simulation collection, training and evaluation use the same fixed layout. New simulation resets choose one of the three regions with equal probability; cube yaw still varies by ±5°. The 15 planned leader recordings are a separate real dataset, not the 100 simulation demonstrations expected by the trainer. Published checkpoints retain their original layout and home; their listed scores are not scores on the new layout.

```bash
python train.py collect-demos
python train.py pipeline --run-root runs/fixed-frame-cube
```

The trainer uses 100 successful IK demonstrations. The state policy teaches the visual actor (weight 1); the critic can read simulator state, but deployment only needs wrist/external RGB and joint/command history. Both stages use 8 environments, UTD 1 and a 40 ms nominal command delay. The fixed-frame recipe retains the 250/5 actuator model with independent ±20% gain DR, cube mass/friction DR, and the physical lift-and-place success rule. No new termination or penalty for dropping the cube is introduced. No new training is started by the real recording command.

The optional historical `--controlled-placement` rule is stricter: release the entire lifted cube over the opening at ≤10 mm above the table; landing drift must be ≤3 mm. It must remain inside, on the table, moving ≤10 mm/s and free of gripper contact for 0.5 s. This is the existing rule, not a new drop penalty.

**Reproducing an older result?** Use its explicit `--data-dir` and flags. The [historical table-height dataset](data/horizontal-table-dr-demos/demos.npz) and [its replay audit](data/horizontal-table-dr-demos/placement-audit.json) are retained; their varying table heights and near-side starts are **not** used by the new task.

## Deploy on a real SO-101

Use the [2.91M horizontal-grasp RGB actor](data/deployment/visual_actor_horizontal_critic_state_only_2910000_placement85pct.pt), the best of the 3M run: **98/100 lifts, 85/100 placements in simulation** (seeds 1,000,000–1,000,099). Always pass the same `--policy` to homing and motion; without it, `check`, `test` and `run` use the older 870k actor.

These four steps assume a calibrated lab arm. For a new arm, complete the [first-time setup](#first-time-setup) below first. Connect the follower, motor power, wrist camera and external RealSense; close teleop and other camera apps. Run each block in the **same terminal**.

**1. Select the policy, list the cameras and preview home (no position commands).** The path below is for the lab Mac; use your own clone path elsewhere. Support the arm when connecting: even a read-only connection can briefly cycle torque.

```bash
cd /Users/mintaekim/Desktop/hrl/so101/pick_and_place
conda activate so101
so101_actor=data/deployment/visual_actor_horizontal_critic_state_only_2910000_placement85pct.pt
python deploy.py devices
sudo "$CONDA_PREFIX/bin/python" deploy.py --home-only --policy "$so101_actor"
```

The preview should show target `[0, -43, 38, 55, -90, 30]` (five joint angles in degrees, then gripper opening out of 100) and `commands_sent: 0`. If coming from the old 0° wrist home, use supervised teleoperation to get close to the horizontal pose first; never bypass the 45° homing guard.

**2. Home the arm, then check the cameras.** This first command **moves the arm**. Empty the gripper, clear the path and keep the power switch within reach. There is no collision checking.

```bash
sudo "$CONDA_PREFIX/bin/python" deploy.py --home-only --policy "$so101_actor" --execute
```

After homing, place the red cube beside the green frame, outside it and clear of the homing path. Move your hands away, then run the read-only check:

```bash
sudo "$CONDA_PREFIX/bin/python" deploy.py check --policy "$so101_actor"
```

**3. Run a 1-second test only after `PASS`.** In the printed session directory, check that `check/wrist_actor.png` faces the jaws and `check/external_actor.png` shows the cube and frame together.

```bash
sudo "$CONDA_PREFIX/bin/python" deploy.py test --policy "$so101_actor" --execute
```

**4. Run a 10-second episode.** Proceed only if the short test moved freely, without hitting, snagging or stalling. Reset the cube and clear the path before running:

```bash
sudo "$CONDA_PREFIX/bin/python" deploy.py run --policy "$so101_actor" --execute
```

`test` and `run` each repeat the camera check and home first. The full episode sends 250 policy commands (25 Hz) and does not stop early on placement. Watch whether the jaws **open after the cube reaches the frame**. Normal `run` saves command/feedback logs and start images, not continuous video; use a separate camera or phone if you want to review the release. Ctrl+C stops new commands but retains torque; support the arm before cutting power.

### First-time setup

<details>
<summary>Set up, calibrate and measure a new arm. Skip if already done on this setup.</summary>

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

**Camera setup.** Use the Innomaker wrist camera (640×360 RGB) and external D435i (640×480 RGB), both at 30 fps. Start with the external lens about 42 cm above the table, the fixed green frame centred 20 cm inward from the robot-side table edge and the red 14 g cube outside it. This RGB policy needs neither depth nor checkerboard calibration. On the lab Mac, `sudo` is for RealSense USB access. Then follow the [four deployment steps](#deploy-on-a-real-so-101) above.

</details>

<details>
<summary>Optional: record a 2-second grasp for diagnosis</summary>

If the arm misses the cube, use this **instead of** a full trial. After a clean 1-second test, leave both cameras fixed, reset the cube and frame, and clear the homing path. This repeats the same preflight and homing, then sends at most 50 policy commands.

```bash
sudo "$CONDA_PREFIX/bin/python" deploy.py diagnose --policy "$so101_actor" --execute
```

Open `motion/diagnose.mp4` in the printed session directory. Left is wrist, right is external: the same cropped RGB views used by the policy, with tick time, measured joints and the targets actually sent. **Was the cube between the jaws when closing began, and did it stay there as they closed?** The measured opening is **before** that tick's send (0 = closed, 100 = open), not its response. For a closer look, `motion/frames.npz` contains lossless native RGB (`wrist[i]`, `external[i]`, `step[i]`); `i` matches `diagnostic_frame` in `motion/steps.jsonl`, including per-camera frame IDs and arrival times. The views are paired by policy tick, not synchronized exposure. Media is saved after disconnect; an interrupted trial keeps the captured prefix without retrying motion.

</details>

<details>
<summary>Device selection, checks and troubleshooting</summary>

- This [legacy home preview](data/deployment/sim_home_wrist_external.png) shows the view order (wrist left, external right), not the target pose for horizontal grasp. Repeat the check and the 1-second test after changing the policy, camera pose or arm setup.
- `devices` shows only the wrist and RealSense, with their actual macOS indices (which can change). The built-in Mac camera is hidden and cannot be opened by this runner, even with a manual index. Device lookup uses built-in macOS tools: no Swift or Xcode setup. The wrist is selected by its exact USB name (`Innomaker-U20CAM-1080p-S1`), the external by RealSense **SDK serial** `231522073036` (not its UVC index), and the follower by USB serial `5B61032948`. An absent or ambiguous wrist stops deployment; no other camera is substituted.
- A motion stage must first pass 125 read-only ticks at 24–26 Hz. **Each** camera must deliver at least 25 fresh frames/s, supply a new frame on at least 90% of ticks, and stay within the 100 ms host-arrival age limit. The check and motion within one command share the same open devices. A stale frame, robot read error or missed 40 ms deadline stops commands. There is no automatic motion retry.
- Home depends on the policy: wrist roll is −90° for horizontal grasp and 0° for the older independent-roll actors. A joint more than 45° from home is refused; reposition roughly nearer in free space, never override the limit. The policy starts only after five readings within 3° per arm joint and 5 gripper units. Always pass the same `--policy` to home-only and to motion.
- Every stage that captures data gets a **new** `runs/hardware/<UTC timestamp>_<stage>/`. The path is printed at startup. See `result.json` for the outcome or failed phase, `check/` for previews and the dry log, and `motion/` for homing, targets and feedback. After motion, the terminal also reports each target's error at the **next** joint read (degrees; gripper in 0–100 units). This measures tracking, not grasp success. `--output` must be new; session directories belong to the invoking user even under sudo.
- To switch policies, use the same trusted `--policy` path in `check`, `test`, `diagnose` and `run`. A depth-enabled actor requests aligned depth **only** from the external RealSense; the diagnostic video records RGB. For a different rig use the appropriate `--port`, `--robot-id`, `--external realsense:SERIAL` and/or a **verified** `--wrist uvc:INDEX` (also for non-macOS wrists). Never substitute the FaceTime or external view for the wrist. If streaming or feedback fails, fix the connection and repeat `check` before motion.

</details>

## Record real demos with the leader: one attempt per run

Collect **5 beyond the frame, 5 left, and 5 right**. Fix the frame centre as described above. “Far” is the side opposite the robot; left and right are as seen in the external camera. Each invocation saves or discards one operator-confirmed pick and disconnects without homing again.

**Once:** activate `so101`, calibrate the follower as above, and identify the **leader** port (list ports with and without the leader plugged in). Do not use the follower port; the collector selects it automatically.

```bash
python -m serial.tools.list_ports -v
leader_port='/dev/cu.usbmodem5B140324691'  # lab Mac example; verify your leader port

# Skip this if my_leader is already calibrated.
lerobot-calibrate --teleop.type=so101_leader --teleop.port="$leader_port" --teleop.id=my_leader
```

**Run this once per attempt.** It selects the next unfilled slot and checks both arms and cameras. Add `--side left`, `--side right` or `--side far` to choose a region.

```bash
sudo "$CONDA_PREFIX/bin/python" -m demos.real --leader-port "$leader_port" --execute
```

1. **Prepare (not recorded).** Start with empty jaws and a clear path. If all joints are within their configured limits but any is over **45°** from home, you can use Enter for a slow leader-guided return. Once within 45°, Enter authorizes automatic homing. An **out-of-bounds** joint is different: motion stops with its measured angle and allowed range. Support the arm before switching off motor power, reposition nearer home with torque off, then restore power and run `--check` instead of `--execute` to verify. Never force a powered joint or bypass the bounds.
2. **Set up and record.** At `HOLD at home`, the leader is disengaged: **only now place the object** on the prompted side. Set the leader jaw roughly as open as the follower (~30/100), clear your hands, then **Enter** to record. No arm angles to match. Lift, carry, gently release inside the frame and retreat. The wrist starts at −90°; all five arm joints follow the leader independently within deployment speed and acceleration limits.
3. **Stop and rate.** **Enter** ends motion early; otherwise it stops at 10 s. Another 0.52 s is recorded without new commands. At the result prompt, **Enter** saves and exits if you saw a lift and the object settled fully inside without jaw contact for at least 0.5 s. **r** or **q** discards and exits. Nothing starts automatically. Setup, return and homing are never part of the file.

Run the same command when ready for the next attempt: success advances the slot, a discard leaves it available. Accepted files in `data/real-cube-15/` are never overwritten. `python -m demos.real` shows counts offline. Support the follower on connection and keep the power switch accessible. Ctrl+C stops new commands; disconnect retains follower torque. There is **no collision checker**.

Each lossless `.npz` opens with `np.load(path, allow_pickle=False)`. For **T** actions, the first T rows of `wrist_rgb` (640×360), `external_rgb` (640×480), `measured` and `command_history` are the pre-send actor observations; rows from T onward are read-only confirmation. `action[T,6]` is the normalized input before limiting; `requested[T,6]` is the limited target; `sent[T,6]` is what the driver returned after transmission, **not** measured feedback. Five joint values are degrees; the sixth is gripper opening (0–100). Frame IDs, per-view arrival/device times and actual leader/follower read and send intervals are stored alongside the data. Images are paired by control tick, not synchronized exposure. No simulator state or fabricated reward is stored.

## Identify the servos (optional, no cameras)

The six-axis command in [first-time setup](#first-time-setup) measures 12 signed trials per axis: fit ±5° and ±2°, validate on unseen ±3.5° (gripper: ±16, ±8, ±12 opening units). Commands run at 25 Hz with feedback up to 100 Hz. Weak but safe responses are logged; a stall, unsafe return, or communication fault stops motion. After correcting a fault, preview the remaining trials with `python sysid.py --resume runs/sysid/SESSION`; add `--execute` only with empty jaws and a clear path. It rechecks the rig and homes before continuing. To refit completed data offline, use `python sysid.py --analyze runs/sysid/SESSION`.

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
