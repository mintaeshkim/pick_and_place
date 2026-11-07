# M8: 3-D transport with online GC-SAC + HER

M8 isolates the learning problem before returning to precise table placement. The SO-101 model,
30 Hz joint-delta action, joint limits, acceleration limits, and FK safety path are unchanged.

## Task

- The 3 cm cube starts at a random table position and the arm starts at `HOME`.
- The goal is a table-frame `(x, y, z)` point. Eighty percent are airborne from 6--20 cm; the rest
  are on the table so the training distribution contains simpler object motion as well.
- Success is `||cube_xyz - goal_xyz|| <= 3 cm` at any timestep.
- Reward is `0` on success and `-1` otherwise. Episodes have a fixed 10-second horizon and do not
  terminate on success.
- The policy still receives the RGB-estimated cube position. MuJoCo truth is used only for reward,
  HER relabeling, evaluation, and diagnostics.

This definition deliberately has no release, settle, staged reset, shaped reward, demonstration,
success oversampling, or curriculum.

## Hindsight replay

At the end of every online episode, each real transition is stored once. Four additional copies are
stored with goals sampled uniformly from cube positions achieved later in the same episode
(`future_k=4`). The goal occupies the final three actor-state values, so relabeling changes only the
condition and recomputes the same sparse reward.

The policy state contains three observation cores, two previous actions, and one current 3-D goal:
`3 * 11 + 2 * 6 + 3 = 48` values. Keeping the goal only once makes relabeling explicit and avoids
inconsistent goals inside observation history.

## Smoke test

```bash
MUJOCO_GL=glfw python scripts/train_gc_sac.py \
  --run-dir runs/m8-her-smoke \
  --steps 1200 \
  --source oracle \
  --eval-source oracle \
  --episode-seconds 2 \
  --hidden-dims 64 64 \
  --replay-capacity 10000 \
  --batch-size 64 \
  --random-steps 300 \
  --checkpoint-interval 600 \
  --evaluation-interval 600
```

## GPU baseline

```bash
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl venv/bin/python scripts/train_gc_sac.py \
  --run-dir runs/m8-3d-her-vision-seed0 \
  --steps 1000000 \
  --source vision \
  --eval-source vision \
  --future-k 4 \
  --seed 0
```

M7 checkpoints use a different task, observation, replay, and reward contract and are intentionally
rejected by the M8 resume loader. They remain preserved for diagnosis.
