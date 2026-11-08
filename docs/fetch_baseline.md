# Official Fetch SAC+HER baseline

This control experiment runs the project's SAC learner on the unmodified
`FetchPickAndPlace-v4` environment from Gymnasium-Robotics 1.4.2.

- State: Fetch `observation` (25) plus `desired_goal` (3)
- Action: the official normalized 4-D Cartesian/gripper action
- Episode: 50 steps at the environment's 25 Hz control rate
- Reward: official sparse `-1/0` reward with a 5 cm success radius
- HER: future goals sampled from the same episode at minibatch time, `k=4`
- Normalization: running observation and goal statistics clipped to `[-5, 5]`
- Exploration: independent random actions for the initial 10k steps, then stochastic SAC
- Curriculum, history stacking, vision, and demonstrations: none

The run keeps one resumable `checkpoint.pt`, overwriting it at each checkpoint interval.

```bash
MUJOCO_GL=egl python scripts/train_fetch_sac.py \
  --run-dir runs/fetch-pick-place-sac-her-seed0 \
  --steps 1000000 \
  --seed 0
```

The gate for moving to the SO-101 parity environment is at least 90% deterministic success over
100 fixed evaluation seeds.
