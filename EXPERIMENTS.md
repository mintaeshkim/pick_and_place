# Evaluation and experiments

The [RGB policy](data/policies/rgb_policy.pt) reached 97/100 placements in its best MuJoCo evaluation. Repeat evaluations on the same starting conditions placed 89–93/100. Hardware observations are reported separately below.

## Task and training

- **Task:** a 30 mm, 14 g cube and a 55 g frame on the 0 mm tabletop. The frame centre varies in x = 22–26 cm and y = −4 to +4 cm relative to the base. The cube starts outside the frame; both initial yaws vary by ±5°. The 100 successful IK demos contain 25 starts per side and 21,502 transitions. Regions are balanced for demo collection, not forced to be equiprobable during RL.
- **Success:** both jaws must have contacted the cube while its bottom was above the 19 mm frame. It must then be entirely inside the opening, on the table, free of gripper contact and moving at ≤10 mm/s. Success ends the episode; otherwise it times out after 250 actions. There is **no** 0.5 s dwell, release-height cap or 3 mm landing-drift test in this version.
- **Control and perception:** five independent arm joint increments relative to the previous command, plus absolute gripper opening. 25 Hz, fixed 40 ms delay for arm and gripper, wrist home 0°. MuJoCo position actuators use nominal 250/5 with gain DR; mass/friction DR starts with state training, camera/lighting/color DR with visual training. Both RGB views are 160×90 at the actor; the external camera is centred at 42 cm. The white LEGO scene uses MSAA 4 and shadows.
- **Learning:** 8 environments, batch size 256 (half online, half demos), γ = 0.98. The reward is −1 until success and 0 on success, plus a command-change cost with weight 0.05. Goals are sampled as recorded; hindsight relabeling is off. The state teacher trains for up to 500k transitions with four critic updates per actor update. RGB training uses up to 1M transitions, one critic update per actor update, and a fixed teacher with weight 1.0. The critic sees simulator state; the deployed policy uses RGB, measured joints and command history.

| Configuration | Visual training step | Teacher step | Lifts / 100 | Placements / 100 |
|---|---:|---:|---:|---:|
| **RGB policy**, nominal actuator gains 250/5 | 870k | 215k | **97** | **97** |
| Four RGB critic updates per actor update | 840k | 215k | 88 | 85 |
| External camera depth added | 690k | 215k | 93 | 93 |
| One critic update per actor update for the state teacher | 440k | 350k | 95 | 94 |
| Independent demo → state → RGB training run | 820k | 350k | 95 | 92 |
| Actuator gains fitted from six-axis hardware measurements | 650k | 495k | 97 | 95 |

Both the 215k and 350k state teachers reached 100/100 lifts and placements. The RGB policy's 97/100 is the best training checkpoint on **one fixed set of 100 seeds**, not a held-out test set. It placed 93/100 in a video evaluation, 89/100 and 93/100 in two GPU evaluations, and 89/100 (92 lifts) in a [Mac evaluation](reference/release-mac-evaluation.json). All used the same seeds.

[State learning curve](reference/state-evaluation.csv) · [RGB learning curve](reference/rgb-evaluation.csv) · [Repeat evaluations](reference/repeated-evaluations.json) · [Recipe and SHA-256 identifiers](reference/recipe.json)

**Reproducibility.** The 23 model and license files match both training snapshots byte for byte. All 100 demos placed at the recorded terminal step. Across three seeded trajectories, 27 observations matched the training environment on physics, goal, reward, joint inputs and both RGB views. On identical CPU batches, 32 update calls matched the training implementation at both update ratios (4:1 and 1:1). These checks do not guarantee bit-identical GPU retraining.

For inference, use the [pretrained weights](data/policies/). For a full training checkpoint, decompress the corresponding `*_training.pt.gz` from the [release](https://github.com/mintaeshkim/pick_and_place/releases/tag/so101-rgb-870k-v1) as `best_checkpoint.pt`. Copy the [state](reference/state-run.json) or [RGB](reference/rgb-run.json) manifest beside it as `run_config.json`. The checkpoint includes the optimizer and replay buffer.

## Task and controller comparisons

The goal or control rules below differ from the baseline, so their scores are not directly comparable with 97/100.

| Experiment | Recorded result | Interpretation |
|---|---|---|
| Reward only for placement by the 10 s deadline | Best state 41/100 at 460k; RGB 7/100 through 290k | The state teacher and RGB policy both struggled under this objective. |
| Require explicit align → grasp → place | State best 17/100; adding stage to state actor/critic reached 72/100 | Hand-written progression changed the learning problem. It is absent from the release. |
| Stricter release/landing, four sides | 815k state teacher: 99/100 placed; RGB without/with external goal mask: 76/71 | Release ≤10 mm, drift ≤3 mm and 0.5 s stability are not the original goal. Adding a mask did not improve this comparison. |
| Three sides, stricter landing, 3M visual budget | State-only critic 84/100; + detached RGB 81/100; + detached RGB and finger contacts 77/100 | Extra information was for the training critic, not the deployed actor. |
| Horizontal grasp, pan-linked wrist, −90° home | 2.91M RGB: 98 lifts, 85 placements. With 0/5/10 mm tabletop DR, best recorded: 93 lifts, 76 placements | Grasp/lift looked better in supervised hardware trials, but some trials held the cube instead of releasing it. No measured hardware success rate. |
| Stable-grasp rule added to frozen 2.91M policy | Original / true-state alignment / RGB alignment: **86 / 33 / 33** placements in one paired run; original repeat 81 | Once true-state closure started, 44/44 lifted. Waiting for alignment did not teach the frozen policy to approach and stop there. [Paired results](reference/diagnostics/stable-grasp.json) |
| Timing and speed, no retraining | 870k at 70% speed: first-close lift 81→64, placement 90→87. Horizontal actor, gripper delay 0/40/80 ms: placement 74/82/81; 40 ms repeat 75 | Simple post-hoc slowing or changing the queue was not a general fix. [Speed](reference/diagnostics/slowdown.json) · [Delay](reference/diagnostics/gripper-delay.json) |

Additional experiments cover Fetch SAC/HER, behavior cloning, DAgger, JSRL, teacher regularization, teacher-free visual TD learning, staged versus from-scratch domain randomization, and real leader-arm demonstrations. The RGB policy uses **simulated cube demonstrations only**; results for a 4 g cylinder or a fixed frame with three start regions describe different tasks.

## Hardware observations

Some real trials succeeded; failures included early closure above the cube and transport without release. Grasping improved in some setups with a raised work surface or a different wrist pose. These observations do not isolate the cause or establish a zero-shot placement rate. A future hardware comparison should record first-attempt lift and released placement separately on the same start positions.

[Experiment code and datasets](https://github.com/mintaeshkim/pick_and_place/tree/rl-experiments-archive) · [Checkpoint results](reference/archived-bests.json) · [Training sources, rendered demos and checkpoints](https://github.com/mintaeshkim/pick_and_place/releases/tag/so101-rgb-870k-v1)
