# SO-101 Pick and Place

Train goal-conditioned RLPD+HER in MuJoCo and evaluate the policy with the command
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

Each episode starts with the cube on the table and runs for 250 steps at 25 Hz.
Half the targets are airborne. The actor observes measured joints, gripper and cube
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
Both sources use future-goal HER with (k=4). RLPD starts from random weights with
ten LayerNorm critics and 20 critic updates per actor update. After 5,000 random
steps, updates run during rollouts. The position reward uses a 25 mm radius.
The cost coefficient for changes in issued commands is 0.05, with scales of
0.1 rad per arm joint and 50 opening units for the gripper. HER recomputes the
position reward and retains the command cost.

```bash
python scripts/collect_sim_demos.py \
  --output data/so101_demos.npz --episodes 50

python scripts/train_so101_rlpd.py \
  --demos data/so101_demos.npz \
  --run-dir runs/so101_rlpd --steps 1000000
```

The scripted collector uses IK to generate examples. It retains trajectories
that lift the cube and finish within 10 mm. Demos record the command settings,
observations, goals, actions, and rewards in a shared sim/real dataset format.
To continue training, add `--resume runs/so101_rlpd/checkpoint.pt` and use the
same dataset, run directory, control settings, and reward.

`progress.csv` records updates and rollout metrics. Every 5,000 steps, the
trainer saves a checkpoint and evaluates 100 fixed seeds. Position success and
contact-confirmed lift are reported separately.

## Fetch baseline

```bash
python scripts/train_fetch_sac.py --run-dir runs/fetch_sac --steps 1000000
```

## Export and evaluation

```bash
python scripts/export_goal_policy.py \
  --checkpoint runs/so101_rlpd/best_checkpoint.pt --output data/deployment/actor.pt
python scripts/evaluate_goal_policy.py --policy data/deployment/actor.pt \
  --output data/deployment/evaluation --episodes 100 --record-seed 1000000
```

Evaluation reports position success, lift, and released table placement within
10 mm for 0.5 seconds. A recorded episode includes a video and FK clearance
checks for the issued commands. `GoalJointPolicy` loads the actor and frozen
normalization on the CPU.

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
