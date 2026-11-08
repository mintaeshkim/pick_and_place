# SO-101 Pick and Place

Deployment-first vision-based pick and place for one 3 cm cube. The first milestone provides the
shared policy contract, a single-cube MuJoCo task, Cartesian safety control, and an RGB cube pose
estimator.

## Runtime path

```text
RGB -> cube pose -> GC-SAC -> Cartesian IK -> joint limits -> FK path check -> SO-101
```

Simulation and the real robot will share every component except the image source and the final
robot driver. MuJoCo ground truth is used only for reward, evaluation, and diagnostics.

## Coordinate and command contract

- Table frame: origin at the robot mount on the table surface; `+x` forward, `+y` left, `+z` up.
- Arm state and commands: degrees, matching LeRobot's SO-101 follower interface.
- Gripper: `0` closed and `100` open.
- Policy action: gripper `(delta x, delta y, delta z)` plus one absolute gripper target.
- IK: position-only damped least squares over the five SO-101 arm joints.
- Joint commands: speed, acceleration, and position limited before the FK safety check.
- Control rate: 30 Hz.

## Local setup

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -e '.[dev,train]'
pytest
python scripts/smoke_sim.py
```

On a headless Linux machine, set `MUJOCO_GL=egl` before running the simulator.

## Implemented milestones

- M0: shared observation and action contracts
- M1: one randomized cube, one randomized planar goal, sparse settled-placement success
- M2: joint speed/acceleration/range limits and FK table/workspace path checks
- M3: calibrated RGB-only red-cube pose estimation
- M4: camera calibration/validation and FK-checked servo response measurement tools
- M5: lift-gated curriculum resets, normalized policy I/O, fast rollout mode, and fixed evaluation
- M6: online GC-SAC with history, replay, automatic entropy, resume, and policy export
- M7: success-gated reset curriculum, automatic promotion, and resumable curriculum state
- M8: random 3-D transport goals, sparse future-goal HER, and coverage-gated reset curriculum
- M9: 4-D Cartesian policy action, MuJoCo Jacobian IK, and restored joint command limits

The conservative motion limits are placeholders. They are sufficient for functional simulator
learning, but must be replaced with measured SO-101 limits before hardware deployment or speed
claims.

See [`docs/m4_hardware_measurement.md`](docs/m4_hardware_measurement.md) for the physical calibration
workflow. Servo motion tools are dry-run by default and require both `--execute` and an interactive
`MOVE` confirmation.

See [`docs/m5_training_environment.md`](docs/m5_training_environment.md) for the training environment,
curriculum stages, normalization contract, and 20-task evaluation suite.

See [`docs/m6_gc_sac.md`](docs/m6_gc_sac.md) for local smoke tests, GPU-server training, checkpoint
resume, and exported-policy evaluation.

M8 replaces the active training task; M5--M7 remain as historical implementation notes. See
[`docs/m8_3d_her.md`](docs/m8_3d_her.md) for the current task, HER contract, and training commands.

## Training server workflow

Development happens locally. Training code and checkpoints will be synchronized through Git:

```bash
ssh -i ~/.ssh/id_ed25519_hrg mkim@128.32.247.209
GIT_SSH_COMMAND='ssh -i ~/.ssh/id_ed25519_so101_pick_place -o IdentitiesOnly=yes' \
  git clone git@github.com:mintaeshkim/pick_and_place.git
```

The M1 Mac remains responsible for the camera, policy inference, safety checks, and robot control;
the GPU server is not part of the real-time deployment loop.

## Attribution

The bundled SO-101 model and meshes come from the Apache-2.0 licensed
[`lerobot/so101-tabletop-mujoco`](https://huggingface.co/lerobot/so101-tabletop-mujoco), itself based
on MuJoCo Menagerie's RobotStudio SO-101 model.
