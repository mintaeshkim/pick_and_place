# SO-101 Pick and Place

A [pretrained RGB policy](data/policies/rgb_policy.pt) for the SO-101 arm. It uses two cameras (wrist and external), joint readings, and recent commands to pick up a red 3 cm cube and place it inside a green frame. You can try it in MuJoCo without a robot or a GPU.

| Scripted demonstrations | RGB policy: selected successful episodes |
|:--:|:--:|
| [![Four scripted pick-and-place demonstrations](reference/media/ik-demos.gif)](reference/media/ik-demos.mp4?raw=1) | [![Four successful pick-and-place episodes](reference/media/rgb-policy.gif)](reference/media/rgb-policy.mp4?raw=1) |

Both previews are from MuJoCo. Click either one to see the wrist and external views at full speed.

## Try it in simulation

```bash
git clone https://github.com/mintaeshkim/pick_and_place.git
cd pick_and_place
conda env create -f environment.yml
conda activate so101
python eval.py
```

This evaluates 100 fixed starting conditions and saves the results to `runs/eval/evaluation.json`. To record an episode, run `python eval.py --record-seeds 1000000 --output runs/eval-video` (requires FFmpeg). Choose a new output directory for each run. On a headless NVIDIA machine, set `MUJOCO_GL=egl`.

**Simulation results:** 97/100 placements in the best training evaluation; 89–93/100 in repeat evaluations on the same seeds. These are not hardware success rates. See the [experiment report](EXPERIMENTS.md) for the success criteria and results.

## Train a policy

Training uses an NVIDIA GPU and [100 demonstrations](data/demos/demos.npz). A state teacher learns from simulator coordinates, then guides the RGB policy during training. Only the RGB policy is needed on the robot.

```bash
python train.py demos     # Render and validate the demonstrations
python train.py state     # Train the state teacher
python train.py rgb       # Train the RGB policy using that teacher
```

To skip teacher training, run `python train.py demos`, then `python train.py rgb --teacher data/policies/state_teacher.pt`. To use the same training images without rendering them, extract the [cached camera views](https://github.com/mintaeshkim/pick_and_place/releases/download/so101-rgb-870k-v1/original-demo-views.tar.gz) into `data/demos/` before running `demos`. See the [training configuration](reference/recipe.json) for hyperparameters.

## Run on a real SO-101

Use a calibrated SO-101 follower, a wrist webcam (640×360), and an external RealSense D435i (640×480, lens 42 cm above the table). Both cameras run at 30 fps. Install the robot dependencies with `python -m pip install -e '.[hardware]'` and the [RealSense Python binding](https://github.com/realsenseai/librealsense/tree/master/wrappers/python).

On macOS, find the wrist camera index with `python deploy.py devices`, the RealSense serial with `python -m robot.check_camera --list`, and the follower port with `python -m serial.tools.list_ports -v`. Replace `YOUR_PORT`, `INDEX` and `SERIAL` below. If USB access requires admin privileges, use `sudo "$CONDA_PREFIX/bin/python"` in place of `python` for capture and deployment.

```bash
lerobot-calibrate --robot.type=so101_follower --robot.port=YOUR_PORT --robot.id=my_follower  # First use only
python deploy.py check --port YOUR_PORT --wrist uvc:INDEX --external realsense:SERIAL
```

Inspect both previews before enabling motion. Support the arm during connection, empty the gripper, clear the homing path, and keep the power switch within reach. **There is no collision checker.** Run the one-second test first; proceed only if it finishes without a deadline error or collision.

```bash
python deploy.py test --port YOUR_PORT --wrist uvc:INDEX --external realsense:SERIAL --execute  # 1 second
python deploy.py run  --port YOUR_PORT --wrist uvc:INDEX --external realsense:SERIAL --execute  # 10 seconds
```

Both commands start from home: joint angles `[0, −43, 38, 55, 0]°` and gripper opening `30/100`.
