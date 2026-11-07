# M6 online GC-SAC

M6 trains one goal-conditioned Soft Actor-Critic policy from online MuJoCo interaction. The desired
table-frame goal is already part of every observation, so the same actor handles every start-goal
pair.

## Policy contract

- normalized observation: three recent 13-value observations plus two previous six-value actions;
- default actor input: 51 values;
- normalized output: five joint deltas plus one absolute gripper target;
- actor and twin critics: two hidden layers of 256 units;
- sparse reward: one only after a valid lifted, released, settled placement;
- discount: 0.995 per 30 Hz control step;
- entropy temperature: learned automatically.

The history encoder is shared by training and the exported policy. The final raw action still passes
through the existing joint limiter and FK path checker.

## Local smoke run

Install the training extra and use CPU locally. PyTorch 2.15 currently crashes in a native MPS
linear operation on this M1 setup, so MPS is not selected automatically.

```bash
python -m pip install -e '.[dev,train]'

python scripts/train_gc_sac.py \
  --run-dir runs/m6-smoke \
  --steps 1000 \
  --device cpu \
  --source oracle \
  --eval-source oracle \
  --episode-seconds 2 \
  --hidden-dims 64 64 \
  --replay-capacity 5000 \
  --batch-size 64 \
  --random-steps 100
```

`oracle` is only an algorithm/debug check. Its success rate is not a vision result and its policy is
not a deployment candidate.

## GPU-server training

Install the CUDA build selected for the server from the
[official PyTorch installer](https://pytorch.org/get-started/locally/), then install this package.
For the current server, one suitable setup is:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .

CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl python scripts/train_gc_sac.py \
  --run-dir runs/m6-vision-seed0 \
  --steps 1000000 \
  --source vision \
  --eval-source vision \
  --seed 0
```

The default curriculum mixture is 50% `place`, 30% `grasp`, and 20% `full`. M7 can replace this
fixed mixture with success-based stage promotion.

## Outputs and resume

Each run contains:

- `progress.csv`: one row per online episode;
- `evaluation.csv` and versioned JSON reports;
- `checkpoint_*.pt`: actor, critics, optimizers, RNG state, and replay buffer;
- `policy_*.pt`: small deterministic actor plus normalization and history metadata.

Resume with the same network, history, and replay-capacity arguments:

```bash
python scripts/train_gc_sac.py \
  --run-dir runs/m6-vision-seed0 \
  --resume runs/m6-vision-seed0/checkpoint_000050000.pt \
  --steps 1000000 \
  --source vision \
  --eval-source vision
```

## Artifact evaluation

The artifact evaluator loads the policy through the raw deployment-facing observation/action
contract. The final gate is 20 fixed tasks times five trials in vision mode:

```bash
MUJOCO_GL=egl python scripts/evaluate_gc_sac.py \
  --policy runs/m6-vision-seed0/policy_001000000.pt \
  --output runs/m6-vision-seed0/final_evaluation.json \
  --source vision \
  --tasks 20 \
  --trials 5
```
