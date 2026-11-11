# SO-101 Pick and Place

Train goal-conditioned RLPD in MuJoCo and evaluate the policy with the command
rule used by the SO-101 hardware adapter. Official FetchPickAndPlace-v4 provides a
separate SAC+HER baseline.

```text
agent/sac/       Soft Actor-Critic
agent/rlpd/      RLPD with an ensemble of critics
agent/           Shared goal normalization, HER replay, and online training
envs/fetch/      Official Fetch environment
envs/so101/      MuJoCo, joint control, demonstrations, and hardware support
scripts/        Training, evaluation, and hardware commands
tests/          Tests for the supported paths
```

## Setup

```bash
conda env create -f environment.yml
conda activate so101
python scripts/smoke_sim.py
pytest -q
```

On a headless Linux machine, set `MUJOCO_GL=egl` for commands that render.

## SO-101 training

The cube starts on the table outside a green square frame. The frame has a
111 × 111 mm outer footprint, 16 mm walls, and a 19 mm height. Its 79 × 79 mm
opening exposes the table. The goal is the center of the frame at cube resting
height. An episode ends on a successful placement or after 250 steps at 25 Hz.
Success requires grasping and lifting the cube above the rim, releasing it
inside the opening, and leaving it fully inside on the table.

The actor observes measured joints, gripper and cube
positions, relative velocity, detection state, and the two latest issued commands.
The observation has 37 values and the goal has three coordinates. Training uses
simulator state by default. `--source vision` uses the RGB cube estimator.

The actor supplies five increments from the previous issued joint target and an
absolute gripper opening. The command rule bounds speed, acceleration, and joint
angles, reserving braking distance at the position limits. The limits are 60°/s and
180°/s² for the first four joints, and 90°/s and 270°/s² for wrist roll.
MuJoCo uses position actuators with Kp 250, Kv 5, a 2.94 Nm force limit, and command
delays of 40 ms for the arm and 80 ms for the gripper.

Each minibatch draws half its transitions from demos and half from online replay.
The physical frame stays at the recorded goal in replay because moving it changes
collisions. RLPD starts from random weights with ten LayerNorm critics and 20
critic updates per actor update. After 5,000 random steps, updates run during
rollouts. The goal reward is −1 until a successful placement and 0 on success.
The cost coefficient for changes in issued commands is 0.05, with scales of
0.1 rad per arm joint and 50 opening units for the gripper.

```bash
python scripts/collect_sim_demos.py \
  --output data/so101_frame_demos.npz --episodes 50

python scripts/train_so101_rlpd.py \
  --demos data/so101_frame_demos.npz \
  --run-dir runs/so101_frame_rlpd --steps 1000000
```

The scripted collector uses IK to generate successful placements. Demos record
the command settings, observations, goals, actions, and rewards through the
terminal step in a shared sim/real dataset format.
To continue training, add `--resume runs/so101_frame_rlpd/checkpoint.pt` and use the
same dataset, run directory, control settings, and reward.
Pass `--task point` to the collector and trainer to use the original point-goal
task with HER. Resuming a run uses the saved task by default.

Use `--num-envs 8 --utd-ratio 4` to collect from eight CPU MuJoCo workers
with batched policy inference. Steps count transitions across all workers.
Each transition after warmup schedules four critic updates and one actor
update. On resume, workers start new episodes with new seeds.

`progress.csv` records updates and rollout metrics. Every 5,000 steps, the
trainer saves a checkpoint and evaluates 100 fixed seeds. Evaluation reports
successful releases and contact-confirmed lifts separately.

## Fetch baseline

```bash
python scripts/train_fetch_sac.py --run-dir runs/fetch_sac --steps 1000000
```

## Export and evaluation

```bash
python scripts/export_goal_policy.py \
  --checkpoint runs/so101_frame_rlpd/best_checkpoint.pt --output data/deployment/actor.pt
python scripts/evaluate_goal_policy.py --policy data/deployment/actor.pt \
  --output data/deployment/evaluation --episodes 100 --record-seed 1000000
```

Frame evaluation reports placement success, lift, and time to successful
placement. A recorded episode includes a video and FK clearance checks for the
issued commands. `GoalJointPolicy` loads the actor and frozen normalization on
the CPU. Saved point-goal runs and actors use their original environment.

## Hardware preparation

Install the hardware tools with `pip install -e '.[hardware]'`. The RealSense
commands use `pyrealsense2` from the SDK installation.

```bash
python scripts/check_realsense.py --list
python scripts/check_realsense.py --usb2-lowres --output data/cameras/check_001
python scripts/rgbd_camera.py capture --serial SERIAL --output data/cameras/board_001
python scripts/rgbd_camera.py calibrate --snapshot data/cameras/board_001 \
  --board-frame --output data/cameras/calibration.json
python scripts/rgbd_camera.py benchmark --calibration data/cameras/calibration.json \
  --output data/cameras/benchmark_001
```

The USB 2 low-resolution mode requests RGB 424×240 at 30 fps and depth
480×270 at 60 fps. Calibration also writes a point list for the `accuracy`
command. Use a surveyed board origin and orientation in the robot frame for
deployment coordinates.

```bash
python scripts/measure_servo_response.py --joint shoulder_pan --step-deg 2 --repeats 5
python scripts/measure_servo_response.py --analyze data/so101_sysid/ours_pan_001
```

The servo measurement command previews the trial plan. To collect, provide
`--port`, `--robot-id`, `--output`, and `--execute` after LeRobot calibration.
Commands default to 25 Hz with separate feedback timestamps.

For robot commands, initialize `JointTargetController` from measured arm angles
and call `LeRobotSO101.send_joint_action` once per control tick. Record the issued
targets in the observation history. The camera-to-policy loop and robot-frame
calibration must be validated on hardware before policy deployment.
