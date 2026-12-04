# RL experiments: what we kept and why

We freeze **870k RGB** as the simulation baseline. It produced the highest recorded RGB placement score under the original frame task and has the demonstrations, teacher, model assets, actor and evaluation history needed to reproduce the experiment. It is **not** a claim that 97% of hardware trials succeed.

## The released experiment

- **Task:** a 30 mm, 14 g cube and a 55 g frame on the 0 mm tabletop. The frame centre varies in x = 22–26 cm and y = −4 to +4 cm relative to the base. The cube starts outside the frame; both initial yaws vary by ±5°. The 100 successful IK demos contain 25 starts per side and 21,502 transitions. Regions are balanced for demo collection, not forced to be equiprobable during RL.
- **Success:** both jaws must have contacted the cube while its bottom was above the 19 mm frame. It must then be entirely inside the opening, on the table, free of gripper contact and moving at ≤10 mm/s. Success ends the episode; otherwise it times out after 250 actions. There is **no** 0.5 s dwell, release-height cap or 3 mm landing-drift test in this version.
- **Control and perception:** five independent arm joint increments relative to the previous command, plus absolute gripper opening. 25 Hz, fixed 40 ms delay for arm and gripper, wrist home 0°. MuJoCo position actuators use nominal 250/5 with gain DR; mass/friction DR starts with state training, camera/lighting/color DR with visual training. Both RGB views are 160×90 at the actor; the external camera is centred at 42 cm. The white LEGO scene uses MSAA 4 and shadows.
- **Learning:** 8 environments, batch 256 (half online, half demos), γ = 0.98. Sparse frame reward (−1 until success, 0 on success), plus the original 0.05 command-change cost. The frame version samples recorded goals; HER relabeling is **off**. State: 500k budget, 4 critic updates per actor update. RGB: 1M budget, 1:1 updates, fixed 215k teacher at weight 1.0 and a simulator-state critic. Deployment uses the RGB actor and measured joints/command history only.

| Original goal, best training evaluation | State teacher | Lift / 100 | Place / 100 |
|---|---:|---:|---:|
| **Released RGB 870k**, original 250/5 actuator | 215k (state UTD 4) | **97** | **97** |
| Same teacher, RGB UTD 4 instead of 1, 840k | 215k | 88 | 85 |
| Same teacher, external depth added, 690k | 215k | 93 | 93 |
| RGB with state UTD 1 teacher, 440k | 350k | 95 | 94 |
| Refactored full pipeline, RGB 820k | 350k | 95 | 92 |
| Six-axis SysID model, RGB 650k | 495k | 97 | 95 |

Both the 215k and 350k state teachers reached 100/100 lift and placement on the original goal. The 97/100 is the maximum over training checkpoints on **one fixed set of 100 seeds**, not a new test set. The frozen 870k actor subsequently placed **93/100** in a paired video evaluation and **89/100 and 93/100** on two independent GPU evaluations of those same seeds. The [release Mac evaluation](reference/release-mac-evaluation.json) gave **92 lifts and 89 placements**, matching the historical Mac counts. Repeat evaluations are not additional independent seeds.

[State learning curve](reference/state-evaluation.csv) · [RGB learning curve](reference/rgb-evaluation.csv) · [Repeat evaluations](reference/repeated-evaluations.json) · [Recipe and SHA-256 identifiers](reference/recipe.json)

**Reproduction checks.** Both archived training snapshots and the release have byte-identical XMLs, meshes and asset license (23 files). Replaying all 100 demos produced 100 placements at the recorded terminal steps. On the release Mac, the original and released environments matched on physics, goal, reward, proprioception and both RGB inputs at 27 observations across three seeded DR trajectories. On identical CPU batches the old and released learners produced identical actor, critic, target, temperature and loss values over 32 update calls at each UTD (4:1 and 1:1). This checks the implementation, not bit-exact end-to-end GPU training.

For an archived best **training** checkpoint, decompress the corresponding `*_training.pt.gz` into a new directory as `best_checkpoint.pt` and copy the [state](reference/state-run.json) or [RGB](reference/rgb-run.json) manifest beside it as `run_config.json`. Its tensor/optimizer/replay file is unchanged; only machine-specific paths in the companion JSON were made relative. Most users only need the two small exported policies in `data/deployment/`.

## Changed tasks and control experiments

These are **different protocols**. Do not rank them against 97% without re-evaluating under one common rule.

| Experiment | Recorded result | What it tells us |
|---|---|---|
| Reward only for placement by the 10 s deadline | Best state 41/100 (460k); RGB 7/100 (290k, run stopped) | The deadline objective was not adopted. |
| Require explicit align → grasp → place | State best 17/100; adding stage to state actor/critic reached 72/100 | Hand-written progression changed the learning problem. It is absent from the release. |
| Stricter release/landing, four sides | 815k state teacher: 99/100 placed; RGB without/with external goal mask: 76/71 | Release ≤10 mm, drift ≤3 mm and 0.5 s stability are not the original goal. Adding a mask did not improve this comparison. |
| Three sides, stricter landing, 3M visual budget | State-only critic 84/100; + detached RGB 81/100; + detached RGB and finger contacts 77/100 | Extra information was for the training critic, not the deployed actor. |
| Horizontal grasp, pan-linked wrist, −90° home | 2.91M RGB: 98 lifts, 85 placements. With 0/5/10 mm tabletop DR, best recorded: 93 lifts, 76 placements | Grasp/lift looked better in supervised hardware trials, but some trials held the cube instead of releasing it. No measured hardware success rate. |
| Stable-grasp rule added to frozen 2.91M policy | Original / true-state alignment / RGB alignment: **86 / 33 / 33** placements in one paired run; original repeat 81 | Once true-state closure started, 44/44 lifted. Waiting for alignment did not teach the frozen policy to approach and stop there. [Paired results](reference/diagnostics/stable-grasp.json) |
| Timing and speed, no retraining | 870k at 70% speed: first-close lift 81→64, placement 90→87. Horizontal actor, gripper delay 0/40/80 ms: placement 74/82/81; 40 ms repeat 75 | Simple post-hoc slowing or changing the queue was not a general fix. [Speed](reference/diagnostics/slowdown.json) · [Delay](reference/diagnostics/gripper-delay.json) |

Other branches explored Fetch SAC/HER as an algorithm check; BC warm starts and demo replay; teacher BC, DAgger, JSRL and teacher regularization; teacher-free visual TD learning; staged vs from-scratch DR; and real leader demonstrations. None of those alternatives, the 4 g cylinder, or the later fixed-frame three-region layout is an input to the released 870k run. The release uses **simulation IK demos only**. In particular, real demos are not silently substituted for privileged simulator transitions.

## Hardware and archive

Some real trials succeeded; failures included early closure above the cube and transport without release. Grasping improved in some setups with a raised work surface or a different wrist pose. These observations do not isolate the cause or establish a zero-shot placement rate. A future hardware comparison should record first-attempt lift and released placement separately on the same start positions.

The [pre-freeze Git tree](https://github.com/mintaeshkim/pick_and_place/tree/rl-experiments-archive) preserves the previously tracked alternatives, including their published actors and later demo sets. [Best-checkpoint records](reference/archived-bests.json) cover the surviving GPU run summaries; this is not a claim that every exploratory run retained a checkpoint. The [870k release](https://github.com/mintaeshkim/pick_and_place/releases/tag/so101-rgb-870k-v1) separately preserves the original state and visual training sources, rendered demo cache and best training checkpoints.
