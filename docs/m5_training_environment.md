# M5 training environment

M5 fixes the environment contract before GC-SAC is added. The default remains deployment-faithful:
RGB is rendered, the cube coordinate comes from the shared vision estimator, and MuJoCo truth is
used only for reset, reward, and diagnostics.

## Curriculum resets

`CurriculumConfig.stage_weights` is ordered as `place`, `grasp`, and `full`:

- `place`: a lifted cube starts securely between the jaws near the goal;
- `grasp`: the open gripper starts above a cube on the table;
- `full`: the cube starts on the table and the arm starts at `HOME`.

The policy still produces joint deltas in every stage. Curriculum reset geometry is not available to
the historical M5 policy and did not add IK to the control path. The active M9 baseline now uses
Cartesian gripper actions and IK. Override a stage for debugging with:

```python
observation, info = env.reset(options={"stage": "grasp"})
```

An episode can succeed only after the cube center has crossed `TaskConfig.lift_height_m` while in
contact with the gripper. Placement must then remain released, settled, and within 10 mm for 0.5
seconds. This prevents a pushing-only policy from receiving the success reward.

The sparse reward is exactly `1` on valid completion and `0` otherwise. Valid completion terminates
the episode; reaching the time limit truncates it. The two conditions are never reported together.

## Policy normalization

Wrap the environment with `NormalizedEnv`. It maps the 13-value observation and six-value action to
`[-1, 1]`. `PolicyCodec` is the same transformation that deployment will use:

```python
from so101_pick_place import NormalizedEnv, PickAndPlaceEnv

env = NormalizedEnv(PickAndPlaceEnv(include_pixels=False))
```

The normalized action decodes to five bounded joint deltas plus an absolute gripper target. The
existing acceleration/range limiter and FK path checker remain downstream of this decoding.

## Fast and faithful modes

Use `observation_source="vision"` for final training and all reported evaluations. It runs the RGB
detector but can omit pixels from the returned observation with `include_pixels=False`.

`observation_source="oracle"` disables rendering and is intended only for algorithm smoke tests,
profiling, and early curriculum debugging. It preserves the policy vector shape but exposes MuJoCo
cube position, so its success rate is not a valid result and its checkpoints are not deployment
candidates.

Benchmark either mode with:

```bash
python scripts/benchmark_env.py --source oracle --steps 1000
python scripts/benchmark_env.py --source vision --steps 100
```

## Fixed evaluation

`configs/evaluation_tasks.json` contains 20 fixed, previously unseen start-goal pairs. Evaluation
always forces the `full` stage. `evaluate_policy` records success rate, placement error, successful
cycle time, safety interventions, and successes per simulated minute. For the final target, run each
pair five times and report all 100 episodes; failures consume their full episode time.
