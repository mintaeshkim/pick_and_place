# SO-101 Pick and Place

Demo → state teacher → visual GC-RLPD → zero-shot deployment on SO-101.
Task: lift a red cube and release it inside a green LEGO frame.

## Setup

```bash
conda env create -f environment.yml
conda activate so101
```

Headless Linux: `MUJOCO_GL=egl`. Videos require FFmpeg.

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

## Train

```bash
python scripts/collect_sim_demos.py --balanced --episodes 100 --seed 10000 \
  --max-attempts 20000 --output data/demos.npz
python scripts/replay_so101_vision_demos.py --source data/demos.npz \
  --output data/rgb_demos --visual-dr
python scripts/train_pipeline.py --demos data/demos.npz \
  --rgb-demos data/rgb_demos --run-dir runs/final
```

The pipeline uses 100 balanced simulation demos and one shared MuJoCo scene.
Both RL stages start from scratch with **8 environments, UTD 4**, and 50/50
demo/online sampling: **state 500k** with mass/friction and gain DR, then
**visual 1M** with all three DR types and best-teacher weight **1.0**.
Best selection uses placement success, then lift success, on 100 fixed seeds.

All stages use **25 Hz, nominal 40 ms latency**, and command-relative joint
deltas with speed/acceleration limits. The sparse task reward includes a 0.05
command-change cost. Success ends the episode after a lift, with the whole cube
inside the frame on the table, no gripper contact, and cube speed ≤10 mm/s.

The visual actor uses RGB plus joint/command history; teacher and critics use
simulator state. Wrist RGB is 640×360; external is 640×480, center-cropped to
640×360; both resize to 160×90. Rendering uses MSAA 4, shadows, ambient 0.7,
and lighting DR ×0.9–1.1. Re-render demos after scene changes.

Logs and checkpoints live in the run directory. Individual training scripts
support `--resume`; the pipeline supports `--state-only` / `--continue-visual`.

## Evaluate

```bash
python scripts/evaluate_so101_vision.py \
  --checkpoint runs/final/visual/best_checkpoint.pt --output data/eval \
  --episodes 100 --seed 1000000 --record-seeds 1000000 1000001
```

Evaluation shares the training loop and saved DR settings; videos reuse actor
RGB. `scripts/evaluate_goal_policy.py` evaluates exported state teachers.

## Deploy

The selected deployment model is the 800k visual actor. [Policy weights](data/deployment/visual_actor_800000.pt) · [Windows lab deployment guide](DEPLOY.md)

To deploy a checkpoint from your own training run, install RealSense `pyrealsense2`, calibrate the arm, and set the camera IDs and port.

```bash
pip install -e '.[hardware,train]'
python scripts/export_vision_policy.py \
  --checkpoint runs/final/visual/best_checkpoint.pt --output data/visual_actor.pt
python scripts/deploy_so101_vision.py --policy data/visual_actor.pt \
  --wrist uvc:0 --external realsense:SERIAL --port /dev/ttyACM0 \
  --robot-id lab_follower_20261116 --output data/deployment/trial_001
```

Match native camera sizes; start at `[0, -43, 38, 55, 0]` degrees, gripper `30`.
The runner defaults to reading sensors; add `--execute` to send commands. It
shares simulation preprocessing/limits and logs I/O timing at 25 Hz. Deployment
uses only the actor, RGB, and joints; the operator assesses success and resets.

For this Windows lab setup, use the PowerShell commands and follower ID in
[DEPLOY.md](DEPLOY.md). That guide reads the port/camera IDs from the teleop config
and separates the pending actor download, inference dry run, and motion tests.
