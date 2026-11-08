# SO-101 Pick and Place

Online goal-conditioned SAC with future-goal HER for SO-101 manipulation. The current baseline
keeps the SO-101 model while matching the successful Fetch learning contract as closely as
possible. Deployment constraints are restored only after this baseline learns reliably.

## Control path

```text
training:   RGB cube estimate + robot state + goal
            -> GC-SAC -> bounded Cartesian delta + gripper target
            -> position IK -> joint-range clip -> MuJoCo

deployment: the same path
            -> measured rate limits -> FK emergency check -> SO-101
```

The parity environment uses oracle MuJoCo state, the Fetch 25-D observation layout, a 3-D goal,
a normalized 4-D Cartesian-delta plus gripper action, a 50-step horizon, sparse `-1/0` reward with
a 5 cm radius, running normalization, and sample-time future HER with `k=4`. It has no vision,
history, curriculum, demonstrations, rate limiter, or FK shield. SO-101 workspace bounds are the
only task-distribution difference required by the robot geometry.

The deployment environment remains available separately with RGB estimation, 30 Hz control,
history, measured limits, and FK safety checks.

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

SO-101 under the Fetch learning contract:

```bash
MUJOCO_GL=egl python scripts/train_so101_parity_sac.py \
  --run-dir runs/so101-parity-seed0 \
  --steps 1000000 \
  --seed 0
```

Deployment-oriented SO-101 environment:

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

Both parity runs use the same 25-D observation, 3-D goal, 4-D action, 50-step horizon, sparse
5 cm success reward, normalization, SAC updates, and sample-time future HER with `k=4`.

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
