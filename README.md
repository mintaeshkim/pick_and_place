# SO-101 Pick and Place

Online goal-conditioned SAC with future-goal HER for vision-based SO-101 manipulation.
The current task moves one 3 cm cube from a random table position to a random 3-D goal.

## Control path

```text
training:   RGB cube estimate + robot state + goal
            -> GC-SAC -> bounded Cartesian delta + gripper target
            -> position IK -> joint-range clip -> MuJoCo

deployment: the same path
            -> measured rate limits -> FK emergency check -> SO-101
```

MuJoCo truth is used only for sparse reward, HER, evaluation, and diagnostics. The policy receives
the RGB-estimated cube position. Training has no rate limiter or FK shield; those checks remain
independent deployment safeguards.

The control rate is 30 Hz. A normalized 4-D action maps to at most 6.7 mm of gripper translation
per axis plus an absolute gripper target from 0 (closed) to 100 (open). The 68-D policy state holds
three recent 19-D observation cores, two previous actions, and the current 3-D goal. Reward is
`-1/0` for a 3 cm goal radius over a fixed 10-second episode.

## Repository

```text
agent/              shared learning agents; currently SAC
fetch/              official Fetch environment, HER replay, and training
so101/              SO-101 environment, HER replay, vision, control, and deployment
scripts/             executable training, evaluation, and calibration entry points
configs/             fixed SO-101 evaluation tasks and camera validation points
tests/               unit and end-to-end smoke tests
```

`fetch/` and `so101/` do not import each other. Both use only the generic learner in `agent/`;
their environments, replay buffers, training loops, and policy contracts remain separate.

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

SO-101 GC-SAC + HER:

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

The Fetch run uses the official 25-D observation, 3-D goal, 4-D action, 50-step horizon, sparse
5 cm success reward, sample-time future HER with `k=4`, and no curriculum or demonstrations.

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

## Attribution

The bundled SO-101 model and meshes come from the Apache-2.0 licensed
[`lerobot/so101-tabletop-mujoco`](https://huggingface.co/lerobot/so101-tabletop-mujoco), based on
MuJoCo Menagerie's RobotStudio SO-101 model. See `THIRD_PARTY_NOTICES.md`.
