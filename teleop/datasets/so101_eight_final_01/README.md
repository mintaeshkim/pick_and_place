# SO-101 teleop demonstrations

Eight operator-accepted red-cube pick-and-place episodes, with wrist RGB,
external D435i RGB, measured follower state, requested and sent targets, and
actual host/camera timestamps. Both camera streams contain 4,932 decoded frames.
The complete 25-file dataset is tracked in Git, including both RGB video streams
and the timing sidecars. Other local sample/test datasets remain ignored.

## Corrected directions

Left/right refer to the **external-camera image**, not robot Y or wrist-camera
coordinates. Between/beyond are relative to the robot base and green frame.

| Episode number | Stored index | Cube start | Frame layout |
|---|---|---|---|
| 1-2 | 0-1 | Between arm and frame | A |
| 3-4 | 2-3 | External-image left of frame | B |
| 5-6 | 4-5 | External-image right of frame | C |
| 7-8 | 6-7 | Beyond frame, away from robot | D |

Directions in `episode_notes.json` and `collection_config.json` were corrected
after video review. `annotation_history/` records the original and corrected
labels. Historical config snapshots reflect their original collection-time plan.
Media, measurements, timestamps and recorded start poses were not altered.

## Recorded fields

- `observation.images.wrist`: RGB, 640x360.
- `observation.images.external`: RGB, 640x480; no depth.
- `observation.state`: measured follower joints and gripper.
- `action`: sent target (`q_cmd`); `action.requested`: requested target.
- `timing/`: per-frame actual host/camera times and matching state/action vectors.
- `episode_notes.json`: direction, frame layout, actual starting pose and operator
  success/tail confirmation. Every recorded tail exceeds one second.

Joint order: shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll,
gripper. Five joint angles use degrees; gripper uses 0-100, not millimetres.
The standard LeRobot timestamp is nominal frame time; actual timing is in the
sidecars. Cameras are not hardware synchronized.

## Retained limitation

Starting poses vary and were retained by request. Shoulder lift spans about
22.8 degrees across starts, up to about 17.9 degrees from episode 1. This is not
an identical-start-pose dataset. Keep this limitation with the handoff.

Send this entire directory, including data, videos, metadata, timing, notes and
configuration. From the repository root, validate with:

```powershell
python -X utf8 teleop/validate_dataset.py teleop/datasets/so101_eight_final_01
```
