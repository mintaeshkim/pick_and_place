# SO-101 Pick and Place

Demo → state teacher → visual GC-RLPD → zero-shot deployment on SO-101.
Task: lift a red cube and release it inside a green LEGO frame.

## Setup

```bash
conda env create -f environment.yml
conda activate so101
```

Headless Linux: `MUJOCO_GL=egl`. Videos require FFmpeg.

## Train

```bash
python scripts/collect_sim_demos.py --balanced --episodes 100 --seed 10000 \
  --max-attempts 20000 --output data/demos.npz
python scripts/replay_so101_vision_demos.py --source data/demos.npz \
  --output data/rgb_demos --visual-dr --external-depth
python scripts/train_pipeline.py --demos data/demos.npz \
  --rgb-demos data/rgb_demos --run-dir runs/final
```

The pipeline uses 100 balanced simulation demos and one shared MuJoCo scene.
Both RL stages start from scratch with **8 environments, UTD 1**, and 50/50
demo/online sampling. Train **state for 500k** with mass/friction and gain DR,
then **visual for 1M** with all three DR types and best-teacher weight **1.0**.
Best selection uses placement success, then lift success, on 100 fixed seeds.

All stages use **25 Hz, nominal 40 ms latency**, and command-relative joint
deltas with speed/acceleration limits. The sparse task reward includes a 0.05
command-change cost. Success ends the episode after a lift, with the whole cube
inside the frame on the table, no gripper contact, and cube speed ≤10 mm/s.

The visual actor uses RGB plus joint/command history; teacher and critics use
simulator state. Wrist RGB is 640×360; external is 640×480, center-cropped to
640×360; both resize to 160×90. Rendering uses MSAA 4, shadows, ambient 0.7,
and lighting DR ×0.9–1.1. Re-render demos after scene changes.

Camera DR varies wrist position by ±5 mm, rotation by ±4°, and vertical FOV by
±3°. External position varies by ±30/30/20 mm, pitch/yaw/roll by ±8/8/4°,
and vertical FOV by ±4°. Each camera pose stays fixed for the episode.
The external lens sits 42 cm above the tabletop (40–44 cm with DR). Each reset
independently rotates the cube and frame by up to ±5° about the vertical axis.

For a matched RGB/RGB-D experiment, render once with `--external-depth` on
`replay_so101_vision_demos.py`. Point both visual training runs at that dataset
and pass `--external-depth` only to the RGB-D run. The external depth image
shares the RGB crop, stores millimetres up to 2,000 (zero for missing pixels),
and supplies a fourth channel to the external encoder. Both runs use wrist RGB.

Logs and checkpoints live in the run directory. Individual training scripts
support `--resume`; the pipeline supports `--state-only` / `--continue-visual`.

CUDA visual training keeps demonstration and online replay on the GPU. To compare
RGB and RGB-D, train a second actor from scratch with the same frozen teacher,
demonstrations, DR, and evaluation seeds.

```bash
python -m scripts.train_so101_vision_rlpd --steps 1000000 --num-envs 8 \
  --demos data/rgb_demos --teacher-checkpoint runs/final/visual/teacher.pt \
  --teacher-weight 1 --visual-dr --dynamics-dr --actuator-dr --external-depth \
  --run-dir runs/final/rgbd
python -m scripts.compare_runs --reference runs/final/visual --candidate runs/final/rgbd
```

`evaluation_time.csv` records elapsed time and transitions per second at each
evaluation. The comparison reports both runs at the same transition count and
the first evaluations with 90/100 and 100/100 placements.

## Evaluate

```bash
python scripts/evaluate_so101_vision.py \
  --checkpoint runs/final/visual/best_checkpoint.pt --output data/eval \
  --episodes 100 --seed 1000000 --record-seeds 1000000 1000001
```

Evaluation shares the training loop and saved DR settings; videos reuse actor
RGB. `scripts/evaluate_goal_policy.py` evaluates exported state teachers.

## Deploy

The lab Mac uses the 800k visual actor. [Policy weights](data/deployment/visual_actor_800000.pt) · [Mac deployment guide](DEPLOY.md)

To deploy a checkpoint from your own training run, install RealSense `pyrealsense2`, calibrate the arm, and set the camera IDs and port.

```bash
pip install -e '.[hardware,train]'
python scripts/export_vision_policy.py \
  --checkpoint runs/final/visual/best_checkpoint.pt --output data/visual_actor.pt
python scripts/deploy_so101_vision.py --policy data/visual_actor.pt \
  --wrist uvc:0 --external realsense:SERIAL --port /dev/ttyACM0 \
  --robot-id my_follower --output data/deployment/trial_001
```

Match native camera sizes; start at `[0, -43, 38, 55, 0]` degrees, gripper `30`.
The runner defaults to reading sensors; add `--execute` to send commands. It
shares simulation preprocessing/limits and logs I/O timing at 25 Hz. The 800k
actor uses RGB and joint feedback/history. An RGB-D export also requests
aligned depth from the external RealSense. The operator assesses success and resets.
