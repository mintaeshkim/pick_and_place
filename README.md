# SO-101 Pick and Place

Train an SO-101 in MuJoCo to pick up a 30 mm cube and release it inside a green frame.

- `envs/so101_state` contains the state-based GC-RLPD task and its original XML.
- `envs/so101_vision` contains the wrist and external RGB scene for visual RL.
- `envs/fetch` contains the FetchPickAndPlace-v4 SAC+HER baseline.

## Setup

```bash
conda env create -f environment.yml
conda activate so101
```

Set `MUJOCO_GL=egl` for rendering on a headless Linux GPU.

## Train

Download the 50 demonstrations and train with one environment and UTD 4.

```bash
gh release download so101-state-v1 -p so101_frame_demos_50.npz -D data
python scripts/train_so101_rlpd.py --demos data/so101_frame_demos_50.npz \
  --run-dir runs/state-100k --steps 100000 --seed 0 --utd-ratio 4
python scripts/train_so101_rlpd.py --demos data/so101_frame_demos_50.npz \
  --run-dir runs/state-200k --steps 200000 --seed 0 --utd-ratio 4 \
  --resume runs/state-100k/checkpoint.pt
```

To collect new demonstrations, run `python scripts/collect_sim_demos.py --output data/demos.npz`.
Pass `--task point` to both the collector and trainer for the point-goal task.

## Evaluate

The 190,051-step actor placed the cube successfully in 476 of 500 held-out
episodes on the GPU server. The full training checkpoint, run config, and demos
are available in the [state baseline release](https://github.com/mintaeshkim/pick_and_place/releases/tag/so101-state-v1).

```bash
python scripts/evaluate_goal_policy.py --policy checkpoints/so101_state_best.pt \
  --output data/state_eval --episodes 500 --seed 3000000 --record-seed 3000000
```

To export a new actor, run `python scripts/export_goal_policy.py --checkpoint runs/state-200k/best_checkpoint.pt --output data/actor.pt`.

## Train with RGB

The actor takes wrist and external RGB with 18 joint and command values.
The RLPD critics use simulator state and the frame goal.

```bash
python scripts/replay_so101_vision_demos.py --source data/so101_frame_demos_50.npz \
  --output data/so101_vision_demos_50
MUJOCO_GL=egl python scripts/train_so101_vision_rlpd.py --demos data/so101_vision_demos_50 \
  --run-dir runs/vision-pilot --steps 50000 --utd-ratio 4
```

## Preview RGB

```bash
python scripts/preview_vision.py --output data/vision_preview
python scripts/check_realsense.py --usb2-lowres --output data/cameras/rgb_check
```

The RealSense capture command uses the SDK's `pyrealsense2` bindings.
