# SO-101 Pick and Place

Online goal-conditioned SAC with future-goal HER for SO-101 manipulation. The current experiment
uses state observations, direct joint deltas, and native MuJoCo position actuators. Fetch
is retained as the algorithm check.

## Control path

```text
25-D state + 3-D goal
-> SAC -> five joint deltas + absolute gripper opening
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
agent/              SAC, goal normalization, replay, and shared training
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

Collect 50 verified simulation demonstrations (25 table goals and 25 air goals), then train
BC, validate closed-loop grasp/lift, and warm-start the critic with demo-HER before full-reset
online SAC+HER:

```bash
MUJOCO_GL=egl python scripts/collect_sim_demos.py \
  --output data/so101_sim_demos_native_pd_50.npz \
  --episodes 50

MUJOCO_GL=egl python scripts/train_so101_sac.py \
  --run-dir runs/so101-native-pd-distribution-bc-seed0 \
  --demos data/so101_sim_demos_native_pd_50.npz \
  --steps 1000000 \
  --seed 0
```

BC maximizes demo likelihood under the same tanh-Gaussian distribution used by SAC, learning
both the mean and variance. Exact ±1 labels are treated as ±0.999 during BC so their inverse
tanh is finite (a 0.05-point gripper-opening difference). The recorded data and actuator action
mapping retain their existing units.

After BC, both deterministic and stochastic policies must lift the cube in at least 80% of
20 held-out full-reset episodes. A lift requires cube center height ≥60 mm and gripper contact
for at least 0.2 seconds; merely reaching a nearby table goal does not count. Training-seed
rollouts are also reported when simulation demo seeds are available. Inspect `bc_evaluation.json`
for per-episode outcomes. A failed gate saves `bc_checkpoint.pt` and stops before any critic
updates or online collection. Pretraining checkpoints cannot bypass the gate through `--resume`.
`pretraining.csv` records loss, sampled-action error, log probability, latent mean, and log std.
The gate defaults can be set with `--bc-evaluation-episodes` and `--bc-min-lift-rate`.

The demonstrator uses the acceleration-continuous IK revision only as an offline data generator.
It executes the same 6-D joint actions as the policy and records the resulting transitions. No IK
is used by online training or evaluation. Each retained demonstration lifts the cube and stays
within 10 mm of its goal for the final ten frames; table goals also require an open gripper.
Unrepresentable commands and unsuccessful episodes are rejected. Old 4-D Cartesian datasets
remain readable, but cannot be passed to the new 6-D trainer.

The compressed dataset schema is shared by simulation and real collection: fixed-horizon
observations, achieved and desired goals, normalized actions, rewards, termination flags, and
per-episode JSON metadata with `source` set to `sim` or `real`. Demo transitions remain in a
separate replay buffer and are sampled with future-goal HER. Their batch fraction decays from
0.5 to 0.1 over the first 250k online steps; every online episode still starts from a normal full
reset with a new cube and goal position.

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

Fetch and the new SO-101 run share the same SAC implementation, running normalization, sparse
goal reward, and sample-time future HER with `k=4`. Their controller and horizon intentionally
differ because SO-101 training uses actions the physical arm can execute.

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
