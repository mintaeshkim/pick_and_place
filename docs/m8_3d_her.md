# M8: 3-D transport with online GC-SAC + HER

M8 isolates the learning problem before returning to precise table placement. The current baseline
uses a 30 Hz Cartesian action: gripper `(delta x, delta y, delta z)` and an absolute gripper target.
A position-only MuJoCo Jacobian IK converts each request to joint deltas, then measured joint speed,
acceleration, and position limits run before the FK safety path. This same model-based control path
is intended for deployment.

## Task

- Full-task episodes and every evaluation start with the cube at a random table position and the
  arm at `HOME`.
- The goal is a table-frame `(x, y, z)` point. Eighty percent are airborne from 6--20 cm; the rest
  are on the table so the training distribution contains simpler object motion as well.
- Success is `||cube_xyz - goal_xyz|| <= 3 cm` at any timestep.
- Reward is `0` on success and `-1` otherwise. Episodes have a fixed 10-second horizon and do not
  terminate on success.
- The policy still receives the RGB-estimated cube position. MuJoCo truth is used only for reward,
  HER relabeling, evaluation, and diagnostics.

There is no shaped reward, demonstration, success replay, auxiliary loss, or regularization.

## Exploration diagnosis and reset curriculum

The first oracle baseline used only full-task resets. At 100k environment steps it had zero training
and evaluation successes. In its 50.1k checkpoint, only 6 of 167 real episodes moved the cube more
than 1 cm and none lifted it above 3 cm. A scripted diagnostic using the same delta-q limiter and FK
checker lifted the cube from 14.9 mm to 48.1 mm, ruling out the gripper, contact model, and safety
path as blockers.

The remaining problem is coverage: before the cube moves, every future-HER goal is the unchanged
table position, so the replay contains no action associated with an airborne achieved goal. Training
therefore uses the smallest start-state curriculum that creates those transitions:

1. `grasped`: the cube begins held by a randomized top-down grasp.
2. `grasp_ready`: the table cube begins between the open jaws at grasp height.
3. `pregrasp`: the open gripper begins aligned just above the table cube.
4. `full`: the real task starts at `HOME`.

Promotion is based only on sparse success for the next reset stage. `grasp` and `pick` use airborne
goals only, so their unchanged sparse success condition necessarily requires a lift. The default
phases are `carry`, `grasp`, `pick`, `home`, then full-task-only training. Evaluation never uses
these easier resets. During the 50k random warm-up, a sampled action is held for 30 control cycles.

## Hindsight replay

At the end of every online episode, each real transition is stored once. Four additional copies are
stored with goals sampled uniformly from cube positions achieved later in the same episode
(`future_k=4`). The goal occupies the final three actor-state values, so relabeling changes only the
condition and recomputes the same sparse reward.

Each observation core contains cube detection, joint position, last applied joint velocity, gripper
opening, and FK gripper xyz. The policy state contains three cores, two requested Cartesian actions,
and one current 3-D goal: `3 * 19 + 2 * 4 + 3 = 68` values. Replay also stores the requested action,
so the critic can learn the outcome when joint limits or FK safety alter it. Keeping the goal only
once makes relabeling explicit and avoids inconsistent goals inside observation history.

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
  --random-steps 600 \
  --random-action-hold-steps 10 \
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

Joint-delta checkpoints use a different action, history, and replay contract and are intentionally
rejected by the current resume loader. They remain preserved for diagnosis.
