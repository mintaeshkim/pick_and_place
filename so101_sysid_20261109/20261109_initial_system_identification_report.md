# SO-101 system identification results

Date: November 9, 2026. Robot: SO-101 follower, COM10, calibration ID `my_follower`.

Initial latency and step-response recordings cover all five arm joints and the
gripper. Observed mean command-to-motion delay was approximately 47–57 ms in the
selected initial runs. Several joints retained a position offset and did not
reach the defined rise/settling thresholds. Later target-readback tests found no
stored-goal mismatches in the reviewed recordings, but confirmed starting or
return-position errors. MuJoCo Kp/Kd fitting has not been performed.

## Coverage of the requested SysID work

| Requested measurement | What is available | Remaining limitation |
|---|---|---|
| Joint and gripper latency: mean and jitter | Initial measurements for all six motors | Observed motion-detection delay, not isolated communication latency; most joints have few trials |
| Step response: rise, overshoot, settling and stationary error | Initial tests for all six motors, plus targeted diagnostic retests and one 3° shoulder-pan step | Some thresholds were not reached; final-window error is used instead of a proven asymptotic steady-state value |
| MuJoCo Kp/Kd | Recorded physical servo settings and response traces | Simulation gains have not been fitted or validated |
| Velocity and acceleration limits | Gentle sweeps and achieved-speed estimates | Maximum limits have not been identified; acceleration estimates need filtering review |
| Torque/current saturation | Raw current/load logs during ordinary motion | No saturation search, calibrated torque measurement or torque constant |
| Friction, optional | Four slow shoulder-pan cycles | Qualitative reversal data only; no friction coefficients |
| Gripper timing and force, optional | Small-step response and gentle sweep | No full-stroke timing or calibrated grip-force measurement |

## 1. Command–sensor latency: average and jitter

The measured quantity is **observed command-to-motion latency**: host command-start
to the first of three consecutive position samples displaced in the commanded
direction by at least the larger of three times baseline noise and two encoder
ticks. It includes command transport, servo processing, mechanical response,
sensor polling and host scheduling. It is not isolated serial/USB latency or a
servo-side timestamp measurement.

The following table uses the latest completed initial run for each joint. It
excludes earlier exploratory repeats and the later diagnostic retests rather than
pooling different poses, observation windows and readback procedures.

| Joint | Trials | Mean latency (ms) | Jitter: sample std (ms) | Observed range (ms) |
|---|---:|---:|---:|---:|
| Shoulder pan | 20 | 57.09 | 5.06 | 51.42–62.44 |
| Shoulder lift | 2 | 56.68 | 7.19 | 51.60–61.77 |
| Elbow flex | 2 | 47.09 | 7.30 | 41.93–52.26 |
| Wrist flex | 2 | 53.15 | 0.80 | 52.59–53.72 |
| Wrist roll | 2 | 52.36 | 0.04 | 52.34–52.39 |
| Gripper | 4 | 49.92 | 4.76 | 42.84–53.18 |

Position sampling was approximately 100 Hz. Consequently, many latency values
are only resolved to roughly a polling interval; the displayed decimal places
are for traceability, not sub-millisecond physical accuracy. Small sample sizes
make the non-pan jitter estimates preliminary. In particular, wrist roll's 0.04 ms
sample std from two trials does not establish such low true timing variability.

The aggregate standard deviation also includes direction differences. Shoulder
pan's ten positive trials averaged **61.77 ms** (std **0.65 ms**), while its ten
negative trials averaged **52.42 ms** (std **2.26 ms**). Do not interpret the pooled
5.06 ms as isolated direction-independent random communication jitter.

Machine-readable table: [latency CSV](20261109_command_to_motion_latency.csv).

## 2. Joint-angle step response

Commands nominally requested +/-2 degrees for body joints and +/-2 calibrated
gripper units around each run's startup pose. In the original protocol, some
joints did not return to that pose between trials. Actual measured step amplitudes
therefore differed from the nominal command excursion. Metrics below use the
recorded pre-step mean and actual quantized sent target, as implemented in the
analyzer; they are not yet validated actuator parameters across poses and loads.

Definitions:

- **Rise time:** first 10% to first 90% crossing of the measured pre-step-to-target
  change. A missing value means both crossings were not observed in the window.
- **Overshoot:** largest directional excursion beyond the target divided by that
  change, expressed as a percentage. This can include an output that stays beyond
  the target; it does not by itself prove a transient underdamped oscillation.
- **Settling time:** time from command start to the final entry into a band of
  `max(2% of step amplitude, 3 × baseline std, 2 encoder ticks)`, with no subsequent
  exits during observation and at least 0.5 seconds of remaining observation.
- **Final-window error:** target minus the mean of the final second. Magnitudes
  are shown below; signed values remain in the JSON/CSV raw analysis. This is the
  available estimate corresponding to requested stationary/steady-state error,
  not proof of an asymptotic steady-state value.

**NR** means not reached/established within observation, not zero or missing
recording. Count columns identify how many trials produced a rise/settling value.
Shoulder-pan observation was 3 seconds; the other selected initial runs used
5 seconds per step.

| Joint | Direction | Trials | Rise time (ms), successful trials only | Rise count | Maximum computed overshoot (%) | Settling time (ms) | Settled count | Mean absolute final-window error |
|---|---|---:|---|---:|---:|---|---:|---:|
| Shoulder pan | + | 10 | 339.6 | 1/10 | 0 | NR | 0/10 | 0.369° |
| Shoulder pan | − | 10 | 319.3–370.2 | 5/10 | 0 | NR | 0/10 | 0.299° |
| Shoulder lift | + | 1 | 40.3 | 1/1 | 47.1 | NR | 0/1 | 0.703° |
| Shoulder lift | − | 1 | NR | 0/1 | 0 | NR | 0/1 | 3.429° |
| Elbow flex | + | 1 | 51.4 | 1/1 | 36.8 | NR | 0/1 | 0.615° |
| Elbow flex | − | 1 | NR | 0/1 | 0 | NR | 0/1 | 2.637° |
| Wrist flex | + | 1 | 110.0 | 1/1 | 0 | 163.7 | 1/1 | 0° |
| Wrist flex | − | 1 | NR | 0/1 | 0 | NR | 0/1 | 0.879° |
| Wrist roll | + | 1 | 190.6 | 1/1 | 0 | 243.0 | 1/1 | 0.176° |
| Wrist roll | − | 1 | NR | 0/1 | 0 | NR | 0/1 | 0.264° |
| Gripper | + | 2 | NR | 0/2 | 0 | NR | 0/2 | 0.260 units |
| Gripper | − | 2 | NR | 0/2 | 0 | NR | 0/2 | 0.260 units |

Successful-trial rise times are conditional results, not mean rise times for all
trials. Persistent position offsets can prevent 90% crossing and settling even
when the final encoder reading is constant. Larger shoulder-lift/elbow percentages
also depend on their changed pre-step positions and static overrun beyond target;
do not use those percentages alone to infer damping ratio.

Gripper values are calibrated 0–100 scale units, not degrees or millimeters.
Zero recorded variation/error does not prove zero physical motion/error below
encoder resolution. The small-step gripper test does not measure full-stroke
opening/closing duration or grip force.

Machine-readable table: [step-response CSV](20261109_joint_step_response.csv).

## Diagnostic retests: separate from the initial statistics

The revised protocol reads back stored targets and requires the selected joint
to hold within 0.25 units of the starting target for one stable second. It permits
8 seconds for a starting/return check. Readback adds bus transactions; its latency
results are kept separate from the original protocol.

| Retest | Step results | Protocol outcome |
|---|---|---|
| Shoulder lift | No step sent | Starting check failed: 2.198° measured vs 1.758° target, approximately 0.440° error. Stored targets matched in all 8 readbacks. |
| Wrist roll, negative | Latency 53.65 ms; rise NR; overshoot 0%; settling NR; final error magnitude 0.352° | Return failed: 102.110° vs 102.549°, approximately 0.440° error. All 11 target readbacks matched. |
| Wrist flex, negative | Latency 64.03 ms; rise NR; overshoot 0%; settling NR; final error magnitude 1.143° | Protocol completed, including return check. All 11 target readbacks matched. |
| Shoulder pan, positive | Latency 66.58 ms; rise 150.2 ms; overshoot 0%; settling 436.3 ms; final error magnitude 0.176° | Return failed: −5.495° vs −6.022°, approximately 0.527° error. Negative step was not sent. All 11 target readbacks matched. |
| Shoulder pan, positive, nominal 3° step | Latency 62.92 ms; rise 139.6 ms; overshoot 0%; settling NR within 5 s; final error magnitude 0.352°. Actual measured pre-step-to-target change was 3.077°. | Return failed: −3.297° vs −3.736°, approximately 0.440° error. All 11 target readbacks matched. |

The 3° test's 62.92 ms latency is close to the original positive-direction mean
of 61.77 ms and below the earlier positive diagnostic retest's 66.58 ms. These
recordings do not demonstrate a substantial increase in latency with amplitude.
Comparing it only with the direction-pooled 57.09 ms mean is misleading.

These results distinguish a stored target being accepted from the measured joint
reaching it. They support a tracking-discrepancy finding but do not identify its
cause. Possible mechanical, controller, loading, supply or feedback-coordinate
effects require separate diagnosis. No gains were changed in this retest phase.
Elbow and gripper have initial recordings but no completed verified retests.

Analysis correction: summaries were regenerated after fixing floating-point
comparison at the settling-band boundary. An error exactly two encoder ticks
from target now counts inside the band; a numerical epsilon of 1e-9 units is far
below encoder resolution and does not meaningfully widen the physical tolerance.
This establishes the shoulder-pan positive retest's 436.3 ms settling time. Its
subsequent return still failed the independent 0.25-degree criterion. Original
raw measurements and the main initial-run tables are unchanged by this correction.

## Missing times and proposed additional analysis

All rise times currently reported are **target-relative**: 10–90% of the change
from the measured pre-step position to the sent target. A response that stops
short can have zero overshoot, a nonzero final error, no 90% crossing and no
target-band settling time simultaneously. Becoming stationary at the wrong
position does not satisfy the settling definition.

For example, the wrist-flex negative diagnostic moved from 9.670° toward 7.473°
but finished at 8.615°. Its 90% threshold was approximately 7.692°, which it did
not reach. It never crossed below the target, so overshoot was 0%.

**Achieved-response-relative rise times have been proposed but have not yet been
calculated.** That additional metric would use 10–90% of the movement from the
measured initial position to a sufficiently stable measured final response. It
would be reported alongside, not substituted for, target-relative rise time and
final error. No 5° tests have been performed in this dataset.

## MuJoCo Kp/Kd status and interpretation

**MuJoCo Kp and Kd have not been fitted or validated.** The configuration files
record servo registers P=16, I=0, D=32. These are embedded-servo settings and must
not be copied directly into MuJoCo as physical gains.

The recordings provide initial fitting targets: observed delay, directional
response traces, final offsets, and successful rise/settling values where
available. They do not uniquely determine Kp/Kd. A fitting exercise must account
for robot inertia/gravity, actuator formulation, effective delay, friction or
deadband, saturation and position offsets, then validate on held-out traces.
The physical cause of the current tracking discrepancies is unresolved.

## Stationary holding

Latest completed 10-second baseline:
[stationary vibration run](stationary_vibration_all_joints_20261109_134926_243937/).

| Joint | Position std | Peak-to-peak change |
|---|---:|---:|
| Shoulder pan | 0.030° | 0.088° |
| Shoulder lift | 0.201° | 0.879° |
| Elbow flex | 0.133° | 0.440° |
| Wrist flex | 0° resolved | 0° resolved |
| Wrist roll | 0° resolved | 0° resolved |
| Gripper | 0 units resolved | 0 units resolved |

These statistics include initial holding transients and any drift. They are not
isolated vibration amplitudes. Zero variation means no movement resolved by the
recorded encoder signal, not proof of zero mechanical motion.

## Gentle motion sweeps

Each sweep used a sine-cubed displacement about the initial pose. The values below
are the 95th percentile of absolute position-derived speed from a seven-sample
local quadratic fit on actual timestamps. Tracking error compares each position
sample with the latest sent target; it therefore includes dynamic delay.

| Joint | Command amplitude | Cycle period | Estimated speed p95 | Maximum absolute tracking error |
|---|---:|---:|---:|---:|
| Shoulder pan | 3° | 8 s | 4.70°/s | 0.88° |
| Shoulder pan | 3° | 6 s | 5.66°/s | 0.88° |
| Shoulder pan | 3° | 4 s | 7.20°/s | 0.97° |
| Shoulder lift | 2° | 8 s | 2.18°/s | 4.31° |
| Elbow flex | 2° | 8 s | 3.41°/s | 3.43° |
| Wrist flex | 2° | 8 s | 4.35°/s | 1.32° |
| Wrist roll | 2° | 8 s | 4.26°/s | 0.70° |
| Gripper | 2 units | 8 s | 3.33 units/s | 0.52 units |

Sources are the completed `velocity_acceleration_sweep_*` folders for each joint:
shoulder pan at 14:27:42, shoulder lift at 14:29:48, elbow at 14:32:16, wrist flex
at 14:34:02, wrist roll at 14:38:07 and gripper at 14:39:19.

These speeds are achieved estimates under these particular commands, poses and
settings. They do not identify physical maximum velocity. Acceleration estimates
in the JSON summaries are provisional: encoder quantization, short derivative
windows and irregular sampling can generate large apparent acceleration. Review
filter sensitivity and actual traces before deriving simulator limits.

## Slow motion and current/load

The [shoulder-pan friction check](slow_motion_friction_check_shoulder_pan_20261109_144110_093107/)
completed four +/-2° cycles with 12-second periods. This provides directional
position/current/load data for qualitative reversal analysis. It does not identify
Coulomb or viscous friction coefficients. Such fitting would need a calibrated
torque relationship and treatment of gravity, backlash and embedded control.

Current, load, voltage and temperature remain raw register values in the recordings.
No torque constant, physical output torque, current saturation threshold or grip
force was established. No deliberate stall or loaded saturation experiment was run.
Small gripper steps do not measure full-stroke opening/closing time.

An earlier aborted shoulder-pan run reached gripper temperature raw 53, beyond the
software stop of raw 50. The completed friction run reached raw 41. Preserve the
protection threshold and verify feedback units for this servo firmware before
using physical temperature/current units.

## Recommended next work

1. Preserve this report together with the raw CSV, configuration and per-run JSON files.
2. Treat the repeated start/return failures as recorded tracking discrepancies. Stored goals matched in the reviewed diagnostic runs; their physical cause remains unresolved. Do not repeat identical tests solely to force missing times into numbers.
3. Calculate achieved-response-relative rise times from existing recordings where a stable final response and adequate movement resolution support that definition. Keep these separate from target-relative results and final error.
4. Diagnose the shoulder-lift/elbow tracking errors and the return offsets before increasing motion demand or changing physical gains. Inspect mechanics, loading, supply and feedback coordinates as appropriate; current recordings do not isolate a cause.
5. If simulation fitting is next, fit effective delay and actuator response on selected traces and validate on held-out directions/poses. Do not copy servo gain registers into MuJoCo.
6. Plan additional limit, torque/current saturation or force experiments separately if those quantities are required. The gentle sweeps and unloaded current logs do not establish them.

## Source recordings and selection

Initial statistics use these completed runs:

- [Shoulder pan, 20 trials](step_response_latency_shoulder_pan_20261109_135545_505953/)
- [Shoulder lift, 5-second repeat](step_response_latency_shoulder_lift_20261109_140736_178546/)
- [Elbow flex, latest initial repeat](step_response_latency_elbow_flex_20261109_141229_672068/)
- [Wrist flex](step_response_latency_wrist_flex_20261109_141525_187999/)
- [Wrist roll](step_response_latency_wrist_roll_20261109_141356_572179/)
- [Gripper](open_close_timing_gripper_20261109_142001_030831/)

Diagnostic recordings:

- [Shoulder-lift starting check](verified_step_response_latency_shoulder_lift_20261109_150948_349643/)
- [Wrist-roll negative step and failed return](verified_step_response_latency_wrist_roll_negative_20261109_151530_480253/)
- [Wrist-flex negative retest](verified_step_response_latency_wrist_flex_negative_20261109_151729_016231/)
- [Shoulder-pan positive step and failed return](verified_step_response_latency_shoulder_pan_20261109_151838_973784/)
- [Shoulder-pan positive 3° step and failed return](verified_step_response_latency_shoulder_pan_positive_20261109_153235_939285/)

Earlier exploratory runs remain available but are not pooled into the selected
tables. No new physical measurements were performed to prepare this summary.
