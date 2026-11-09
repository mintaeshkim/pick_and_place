# SO-101 Pick and Place

Goal-conditioned RLPD with future-goal HER for SO-101 manipulation. The current experiment
starts online RL from scratch with 50 successful demonstrations, state observations, direct
joint deltas, and native MuJoCo position actuators. Fetch is retained as the SAC algorithm check.

## Control path

```text
25-D state + 3-D goal
-> actor -> five joint deltas + absolute gripper opening
-> q_cmd = clip(q_measured + delta_q, joint_min, joint_max)
-> command latency -> native MuJoCo position actuators
```

`SO101GoalEnv` runs at 25 Hz for 250 steps (10 seconds). Each normalized arm action maps to a
target offset of at most 0.1 rad (5.73 degrees) from the measured angle. The sixth action sets
absolute gripper opening in [0, 100]. Target offsets do not impose a physical velocity limit.
There is no IK, FK shield, rate filter, or custom servo in the policy execution path. The native
position actuators use kp=250, kv=5, and a 2.94 Nm force limit. Only the native PD gains are
tuned: commands are held for each control interval, without interpolation or another motion
profile. These are simulation gains, not identified hardware parameters.

The model retains one command-cycle of arm latency and two cycles of gripper latency. The 25-D
observation contains gripper xyz, cube xyz, their relative position and finite-difference velocity,
measured joints and joint velocities, measured gripper opening, and cube detection state. It
deliberately excludes oracle-only object rotation and angular velocity.

The reward remains sparse (-1 outside a 50 mm goal radius, 0 inside), with future HER and full
resets. Half the goals are on the table and half are airborne. Vision can replace the cube state
estimate later without changing this observation or action contract. Hardware deployment and
domain randomization follow after this state-based experiment.

The earlier Cartesian controller and `SO101FetchParityEnv` remain available for old diagnostics.

## Repository

```text
agent/              SAC, RLPD, goal normalization, replay, and shared training
fetch/              official Fetch environment adapter
so101/              Fetch-parity and deployment-oriented SO-101 environments
scripts/             executable training, evaluation, and calibration entry points
configs/             fixed SO-101 evaluation tasks and camera validation points
tests/               unit and end-to-end smoke tests
```

`fetch/` and `so101/` do not import each other. Their parity runs use the same code in `agent/`,
so the same agent can be used with each environment's observation and action contract.

## Setup

Miniconda or Miniforge is required. The single development environment is named `so101`.

```bash
conda env create --solver libmamba -f environment.yml
conda activate so101
pytest -q
python scripts/smoke_sim.py
```

Update an existing environment with:

```bash
conda env update --solver libmamba -n so101 -f environment.yml --prune
```

On a headless Linux machine, prefix MuJoCo commands with `MUJOCO_GL=egl`.

## Training

The current GC-RLPD+HER run uses the existing 50 verified demonstrations (25 table goals,
25 air goals). Actor and critics start randomly; there is no BC or offline critic pretraining.
To regenerate the data and start a 50k experiment:

```bash
MUJOCO_GL=egl python scripts/collect_sim_demos.py \
  --output data/so101_sim_demos_native_pd_50.npz \
  --episodes 50

MUJOCO_GL=egl python scripts/train_so101_rlpd.py \
  --run-dir runs/so101-rlpd-her-native-pd-seed0-50k \
  --demos data/so101_sim_demos_native_pd_50.npz \
  --steps 50000 \
  --seed 0
```

Every critic minibatch contains 128 demo and 128 online transitions. Both buffers apply
future-goal HER with `k=4`. Ten independent LayerNorm critics learn with 20 critic updates per
online step, then one actor and temperature update. Targets use the minimum of two randomly
selected target critics; the actor uses the ensemble mean. Critics are batched for GPU training.
This follows [RLPD](https://github.com/ikostrikov/rlpd) with goal conditioning and HER added.
The GC adaptation retains the previous actor, discount 0.98, initial temperature 0.2, target
entropy -6, and entropy term in the critic backup.

The first 5,000 simulation steps fill online replay with random actions, without gradient
updates. Subsequently, updates run during each rollout using completed online episodes for
HER future goals. Every episode starts from a full reset. Checkpoints and evaluations are
saved every 5k steps, with 100 fixed evaluation seeds. `progress.csv` records Q, target Q,
temperature, exact update counts, and contact-confirmed lift. A lift requires cube center
height ≥60 mm with gripper contact for at least five steps (0.2 seconds). Goal-position success
is reported separately in `evaluation.csv`. Checkpoints retain replay and sampling RNG states.

The demonstrator uses the acceleration-continuous IK revision only as an offline data generator.
It executes the same 6-D joint actions as the policy and records the resulting transitions. No IK
is used by online training or evaluation. Each retained demonstration lifts the cube and stays
within 10 mm of its goal for the final ten frames; table goals also require an open gripper.
Unrepresentable commands and unsuccessful episodes are rejected. Old 4-D Cartesian datasets
remain readable, but cannot be passed to the new 6-D trainer.

The compressed dataset schema is shared by simulation and real collection: fixed-horizon
observations, achieved and desired goals, normalized actions, rewards, termination flags, and
per-episode JSON metadata with `source` set to `sim` or `real`. Demo transitions remain in a
separate replay buffer and retain a fixed 50% batch share throughout RLPD training.

The earlier BC-gated SAC diagnostic remains in `scripts/train_so101_sac.py`; it is not used
by the RLPD entry point. Official Fetch and older SO-101 SAC experiments remain available below.

Earlier SO-101 Fetch-shaped diagnostic:

```bash
MUJOCO_GL=egl python scripts/train_so101_parity_sac.py \
  --run-dir runs/so101-parity-seed0 \
  --steps 1000000 \
  --seed 0
```

Legacy history/curriculum experiment:

```bash
MUJOCO_GL=egl python scripts/train_gc_sac.py \
  --run-dir runs/so101-seed0 \
  --steps 1000000 \
  --seed 0
```

Official Fetch control baseline:

```bash
MUJOCO_GL=egl python scripts/train_fetch_sac.py \
  --run-dir runs/fetch-seed0 \
  --steps 1000000 \
  --seed 0
```

Fetch uses SAC; the current SO-101 run uses its RLPD extension. Both share running normalization,
sparse goal reward, and sample-time future HER with `k=4`. Their controller and horizon
intentionally differ because SO-101 training uses actions the physical arm can execute.

Evaluate an exported SO-101 policy with the fixed 20-task suite:

```bash
python scripts/evaluate_gc_sac.py \
  --policy runs/so101-seed0/policy_001000000.pt \
  --output runs/so101-seed0/evaluation.json
```

## Hardware preparation

Hardware support is intentionally not installed in the default environment:

```bash
python -m pip install -e '.[hardware]'
```

The camera workflow is `capture_checkerboard.py -> calibrate_camera.py ->
measure_camera_accuracy.py`. `measure_servo_response.py` is dry-run by default and requires both
`--execute` and an interactive `MOVE` confirmation before it can move the arm. Replace all default
motion limits with measured values before physical policy execution.

The camera, policy inference, rate limits, FK check, and robot control run locally on the M1 Mac.
The GPU server is used only for training.
