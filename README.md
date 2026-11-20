# SO-101 Pick and Place

Train an SO-101 in MuJoCo to pick up a 30 mm cube and release it inside a green frame.

- `envs/so101_vision/assets` is the shared MuJoCo scene for demos, state RL, and visual RL.
- `envs/so101_state` implements the task and keeps the original scene for state baseline reproduction.
- `envs/fetch` contains the FetchPickAndPlace-v4 SAC+HER baseline.

## Setup

```bash
conda env create -f environment.yml
conda activate so101
```

Set `MUJOCO_GL=egl` for rendering on a headless Linux GPU.

## Train

For physical leader-follower data collection, use the `lerobot` environment and
follow the [teleop collection guide](teleop/README.md#teleop-data-collection).
It covers eight episodes, scene-ready Enter, manual homing, resume, camera/joint/
command/timestamp fields, direction conventions, and validation. The reviewed
`teleop/datasets/so101_eight_final_01` dataset has eight episodes with corrected
direction labels; its starting-pose variation is documented and retained.
These real-robot LeRobot recordings require conversion before use by the
simulation training commands below.
For new recordings with D435i native and RGB-aligned lossless depth, use
`teleop/collect_depth.py`; the [RGBD collection guide](teleop/README.md#rgbd-recorder-external-depth-plus-both-rgb-views)
includes a camera-only check, sample recording, eight-episode collection and
depth validation. Existing recordings are RGB-only.

Collect 50 demonstrations and train with one environment and UTD 4.

```bash
python scripts/collect_sim_demos.py --output data/so101_frame_demos.npz
python scripts/train_so101_rlpd.py --demos data/so101_frame_demos.npz \
  --run-dir runs/state-100k --steps 100000 --seed 0 --utd-ratio 4
python scripts/train_so101_rlpd.py --demos data/so101_frame_demos.npz \
  --run-dir runs/state-200k --steps 200000 --seed 0 --utd-ratio 4 \
  --resume runs/state-100k/checkpoint.pt
```

Pass `--task point` to both the collector and trainer for the point-goal task.
For 100 demos balanced across the four sides of the frame, run
`python scripts/collect_sim_demos.py --balanced --episodes 100 --seed 10000 --max-attempts 20000 --output data/so101_vision_balanced_demos_100.npz`.

## Evaluate

The 190,051-step actor placed the cube successfully in 476 of 500 held-out
episodes on the GPU server. The full training checkpoint, run config, and demos
are available in the [state baseline release](https://github.com/mintaeshkim/pick_and_place/releases/tag/so101-state-v1).
Run the evaluation below from the `so101-state-v1` tag to reproduce the
original success rule.

```bash
python scripts/evaluate_goal_policy.py --policy checkpoints/so101_state_best.pt \
  --output data/state_eval --episodes 500 --seed 3000000 --record-seed 3000000
```

Evaluation and resume use the saved scene. Older state checkpoints use the
original scene. Pass `--scene vision` to evaluate the state baseline in the shared scene.

To export a new actor, run `python scripts/export_goal_policy.py --checkpoint runs/state-200k/best_checkpoint.pt --output data/actor.pt`.

## Train with RGB

The actor takes wrist and external RGB with 18 joint and command values.
The RLPD critics use simulator state and the frame goal.

```bash
python scripts/replay_so101_vision_demos.py --source data/so101_frame_demos.npz \
  --output data/so101_vision_demos
MUJOCO_GL=egl python scripts/train_so101_vision_rlpd.py --demos data/so101_vision_demos \
  --run-dir runs/vision-pilot --steps 50000 --utd-ratio 4
```

## Preview RGB

```bash
python scripts/preview_vision.py --output data/vision_preview
python scripts/check_realsense.py --usb2-lowres --output data/cameras/rgb_check
```

The RealSense capture command uses the SDK's `pyrealsense2` bindings.
