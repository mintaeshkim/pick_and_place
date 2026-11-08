# SO-101 Pick and Place

Online goal-conditioned SAC with future-goal HER for SO-101 manipulation. Fetch is retained as
the algorithm check; SO-101 training now uses the same controller and observable quantities that
can run on the real arm.

## Control path

```text
camera/encoders + calibrated FK + goal
-> SAC -> normalized xyz delta + absolute gripper opening
-> iterative posture-constrained IK
-> joint velocity/acceleration limits
-> FK table/workspace check
-> MuJoCo or SO-101
```

`SO101GoalEnv` runs at 25 Hz for 250 steps (10 seconds). Its normalized xyz action is limited to the configured
physical speed (4 mm per step with the provisional 0.10 m/s limit), and its provisional model has
one command-cycle of arm latency and two cycles of gripper latency. The 25-D observation contains
gripper xyz, cube xyz, their relative position and finite-difference velocity, measured joints and
joint velocities, measured gripper opening, and cube detection state. It deliberately excludes
oracle-only object rotation and angular velocity.

The IK prioritizes xyz, prefers a top-down grasp posture where reachable, and keeps wrist roll near
the base-pan compensation. Joint position and per-step velocity bounds are part of the IK action
parameterization rather than a post-policy rate filter. The FK check uses 3 mm clearance for arm
links and 0.5 mm for fingers so a valid table grasp is not rejected. These paths are shared by
simulation and deployment. Replace the provisional motion and latency values with hardware
measurements before physical rollout.

`SO101FetchParityEnv` remains as the earlier 50-step Fetch-shaped diagnostic baseline.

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
so the robot model and reachable reset bounds are the meaningful experimental differences.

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

Collect 50 verified simulation demonstrations (25 table goals and 25 air goals), then warm-start
the actor with behavior cloning and the critic with demo-HER before full-reset online SAC+HER:

```bash
MUJOCO_GL=egl python scripts/collect_sim_demos.py \
  --output data/so101_sim_demos_50.npz \
  --episodes 50

MUJOCO_GL=egl python scripts/train_so101_sac.py \
  --run-dir runs/so101-demo-sac-her-seed0 \
  --demos data/so101_sim_demos_50.npz \
  --steps 1000000 \
  --seed 0
```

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
