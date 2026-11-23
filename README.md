# SO-101 Pick and Place

Teach an SO-101 to lift a red cube and leave it inside a green LEGO frame. First an agent learns from simulator state; then it teaches a policy that uses cameras and joint feedback. Only the visual policy runs on the real arm.

## Setup

```bash
conda env create -f environment.yml
conda activate so101
```

Run the commands below from the repo root. Training uses a CUDA GPU. On headless Linux, set `export MUJOCO_GL=egl`. Recording videos requires FFmpeg.

## Train

```bash
python train.py demos   # Collect 100 successful demos and render both cameras once
python train.py state   # Train for 500k transitions; export the best teacher
python train.py rgb     # Train a visual policy from scratch for 1M transitions
python train.py rgbd    # Optional second run: same teacher and demos, plus external depth
```

- **Demos:** [collect](demos/collect.py) 100 successes across the four sides of the frame, starting at seed 50,000. Collection uses nominal physics. [Render and validate](demos/dataset.py) one visually randomized RGB-D cache: RGB uses its two color views; RGB-D also uses external depth. Existing data in `data/so101-dr-from-scratch/` is reused, not overwritten.
- **Training:** 8 environments, UTD 1, half demo and half online samples. State randomizes mass, friction and actuator gains from the start. Visual adds camera and lighting variation; teacher weight stays at 1.0. Both use 25 Hz control and 40 ms simulated command delay.
- **Outputs:** `runs/final/state/teacher.pt`, `runs/final/rgb/policy.pt` and `runs/final/rgbd/policy.pt`. Each is exported from its best checkpoint by placement success, then lift on ties. Use `--run-root` for a separate experiment, `--teacher` to select a different state teacher, or `--resume` to continue a stopped stage.

To follow one training run, read [train.py](train.py) (build the environment and learner) → [rl/loop.py](rl/loop.py) (collect experience and sample batches) → [rl/rlpd.py](rl/rlpd.py) (update the critic and actor). All three stages share this path.

The [scene and cameras](task/world.py), [domain randomization](task/dr.py), and [joint command used in both sim and deployment](robot/control.py) each live in one file. Training lengths and intervals are in [config.py](config.py).

## Evaluate

```bash
python eval.py --record-seeds 1000000 1000001                  # Default: best RGB checkpoint
python eval.py --checkpoint runs/final/rgbd/best_checkpoint.pt  # Same 100 seeds: 1000000–1000099
python eval.py --compare runs/final/rgb runs/final/rgbd         # Compare existing training logs
```

[eval.py](eval.py) uses the same rollout loop as training. Results and requested videos go to a new `eval/` directory beside the visual weights. Use `--policy` for an exported actor. To save a comparison at matching steps, add `--output NEW_DIR` to the `--compare` command above.

## Deploy

```bash
python deploy.py --policy data/deployment/visual_actor_800000.pt \
  --wrist uvc:0 --external realsense:SERIAL --port /dev/ttyACM0 \
  --robot-id my_follower --steps 25 --output data/deployment/dry_001
```

Replace the camera and port IDs with your own. The [included 800k actor](data/deployment/visual_actor_800000.pt) uses RGB; you can also pass a newly trained `policy.pt`. [deploy.py](deploy.py) sends **no position commands without `--execute`**. Follow the [hardware setup and first-motion guide](DEPLOY.md) before enabling motion.
