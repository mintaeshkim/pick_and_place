# SO-101 Pick and Place

A wrist camera, an external RGB camera and one policy: pick up a red 30 mm cube and place it inside a green frame. The **[870k RGB actor](data/deployment/visual_actor_870000_placement97pct.pt)** is the final RL baseline. Its best training evaluation was **97 lifts and 97 placements in 100 MuJoCo episodes**. Separate evaluations on those same seeds placed 89–93/100. These are simulation results, not hardware success rates.

| Scripted IK · 4 training demos | 870k RGB policy · 4 selected eval successes |
|:--:|:--:|
| [![Four scripted pick-and-place demonstrations in MuJoCo](reference/media/ik-demos.gif)](reference/media/ik-demos.mp4?raw=1) | [![Four successful MuJoCo episodes using the released RGB policy](reference/media/rgb-870k.gif)](reference/media/rgb-870k.mp4?raw=1) |

Click either MuJoCo preview for the full-speed MP4 with both external and wrist views.

## Run the policy in simulation

```bash
git clone https://github.com/mintaeshkim/pick_and_place.git
cd pick_and_place
conda env create -f environment.yml
conda activate so101
python eval.py --output runs/eval-870k
```

No robot or GPU is required. The evaluator loads the shipped actor and tests seeds 1,000,000–1,000,099. See `runs/eval-870k/evaluation.json`. To also save wrist and external videos, add `--record-seeds 1000000` (FFmpeg required). Use a fresh output directory each time. On headless NVIDIA systems, set `export MUJOCO_GL=egl`.

## Train

**100 scripted IK demos → state GC-RLPD → freeze the best teacher → RGB GC-RLPD.** The [original demos](data/so101-dr-from-scratch/demos.npz) and [215k teacher](data/deployment/state_teacher_215000.pt) are included. Both stages use 8 environments and 50:50 demo/online replay. The state stage uses 500k transitions and critic UTD 4; the RGB stage uses 1M and UTD 1, a state-only critic, and teacher weight 1.0. Training needs an NVIDIA GPU.

```bash
python train.py demos     # Render and validate the 100 demos; skip rendering if cached
python train.py state     # Train a new state teacher
python train.py rgb       # Use that run's best teacher
```

For the **exact original visual inputs**, extract [original-demo-views.tar.gz](https://github.com/mintaeshkim/pick_and_place/releases/download/so101-rgb-870k-v1/original-demo-views.tar.gz) into `data/so101-dr-from-scratch/` in a fresh clone before running `demos`. Then skip state retraining and run `python train.py rgb --teacher data/deployment/state_teacher_215000.pt`. The cache also contains depth; the 870k actor **only reads RGB**. Fresh training is not guaranteed to reproduce identical weights.

## Deploy on a real SO-101

Use a calibrated follower, wrist webcam (640×360), and external D435i (640×480; lens 42 cm above the tabletop), both at 30 fps. Install `python -m pip install -e '.[hardware]'` and a working [RealSense Python binding](https://github.com/realsenseai/librealsense/tree/master/wrappers/python) on the robot computer. On first use, identify the follower with `python -m serial.tools.list_ports -v`, then calibrate it with `lerobot-calibrate --robot.type=so101_follower --robot.port=YOUR_PORT --robot.id=my_follower`.

On the lab Mac, run **one line at a time**:

```bash
python deploy.py devices                         # Identify wrist by name, RealSense by serial
sudo "$CONDA_PREFIX/bin/python" deploy.py check   # Read-only; inspect both camera previews
sudo "$CONDA_PREFIX/bin/python" deploy.py test --execute  # Home, then move for 1 s
sudo "$CONDA_PREFIX/bin/python" deploy.py run --execute   # Home, then run for 10 s
```

Support the arm during connection. Before motion, empty the gripper, clear the entire homing path and keep the power switch in reach; there is **no collision checker**. Home is **[0, −43, 38, 55, 0]°**, gripper **30/100**. Stop if the 1-second test misses a deadline, binds or collides. On another rig, specify your verified `--wrist`, `--external`, `--port` and `--robot-id`.

[Release and original training sources](https://github.com/mintaeshkim/pick_and_place/releases/tag/so101-rgb-870k-v1) · [Exact environment and checksums](reference/recipe.json) · [Other experiments and hardware findings](EXPERIMENTS.md)
