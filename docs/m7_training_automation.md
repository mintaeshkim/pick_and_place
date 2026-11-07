# M7 training and curriculum automation

M7 keeps one GC-SAC policy and one deployment action path. It changes only the simulator reset
distribution, promoting the run when the current skill's rolling success rate clears its gate.
MuJoCo truth selects success and curriculum stage; the actor still receives only the configured
vision estimate, robot state, history, and goal.

## Default progression

| Phase | Reset focus | Promotion gate |
|---|---|---|
| `release` | low held cube, goal at its current x-y | place 90% |
| `carry` | held cube, goal 15--60 mm away | place 85% |
| `grasp_release` | cube below gripper, local goal | grasp 80% |
| `grasp_carry` | cube below gripper, goal 15--60 mm away | grasp 75% |
| `grasp_task` | cube below gripper, task-distribution goal | grasp 70% |
| `approach` | arm halfway from near-cube pose to HOME | full 70% |
| `home` | HOME arm, reachable curriculum cube | full 70% |
| `full` | HOME arm, random task cube and goal | final phase |

Each gate uses the latest 100 target-stage episodes by default and needs at least 100 samples.
Previous skills remain in the reset mixture after their first phase to reduce forgetting. The final
phase trains only on the real task reset distribution.

During the first 50,000 environment steps, one random action is held for 30 control steps. This
temporally correlated exploration lets the absolute gripper target remain open long enough to
satisfy the unchanged 0.5-second settled-placement criterion and produce initial sparse rewards.
After that warm-up, SAC samples its policy normally.

Every successful rollout is also copied into a 100,000-transition success replay. Once non-empty,
25% of each SAC batch comes from complete successful episodes and 75% from ordinary online replay.
This keeps the sparse terminal reward and its preceding states visible without changing rewards,
policy inputs, actions, evaluation, or the deployment runtime.

Evaluation never follows the curriculum. Every periodic evaluation starts from HOME with the fixed
unseen cube/goal suite, so an easier training reset cannot inflate the deployment metric.

## Local contract smoke test

This checks the full adaptive CLI, logging, checkpoint, and resume path without claiming learned
performance:

```bash
MUJOCO_GL=glfw python scripts/train_gc_sac.py \
  --run-dir runs/m7-smoke \
  --steps 1000 \
  --source oracle \
  --eval-source oracle \
  --episode-seconds 2 \
  --hidden-dims 64 64 \
  --replay-capacity 5000 \
  --batch-size 64 \
  --random-steps 100
```

`oracle` is for algorithm debugging only. A deployment candidate must be trained and evaluated with
`--source vision --eval-source vision`.

## GPU training

From the server clone:

```bash
git pull --ff-only

CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl venv/bin/python scripts/train_gc_sac.py \
  --run-dir runs/m7-vision-seed0 \
  --steps 1000000 \
  --source vision \
  --eval-source vision \
  --seed 0
```

Use a terminal multiplexer for a long run. Resume with the same model, history, replay capacity, and
curriculum arguments:

```bash
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl venv/bin/python scripts/train_gc_sac.py \
  --run-dir runs/m7-vision-seed0 \
  --resume runs/m7-vision-seed0/checkpoint_000050000.pt \
  --steps 1000000 \
  --source vision \
  --eval-source vision \
  --seed 0
```

The checkpoint stores the curriculum phase, rolling success histories, both replay buffers,
optimizers, and random-number states. Resume rejects a different curriculum schedule instead of
silently changing task difficulty.

## Run evidence

- `progress.csv`: episode stage, curriculum phase, success replay size, losses, and safety count;
- `curriculum.csv`: initial phase and every successful promotion;
- `curriculum_config.json`: exact reset schedule and thresholds;
- `evaluation.csv` and `evaluation_*.json`: fixed full-task metrics;
- `checkpoint_*.pt` and `policy_*.pt`: resumable learner and deployment actor.

For an ablation with a fixed reset mixture, use:

```bash
python scripts/train_gc_sac.py \
  --run-dir runs/m7-fixed-seed0 \
  --curriculum fixed \
  --stage-weights 0.5 0.3 0.2 \
  --steps 1000000
```
