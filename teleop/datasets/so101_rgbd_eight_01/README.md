# SO-101 RGBD teleop dataset

Eight operator-accepted pick-and-place episodes, with 4,528 saved robot samples.
Each sample links wrist RGB, external D435i RGB, native Z16 depth, depth aligned
to external RGB, measured follower state, requested/sent targets, and timestamps.

## Download the media

Depth PNGs and RGB videos are tracked using **Git LFS**. With Git LFS installed,
after cloning or pulling the branch run from the repository root:

```powershell
git lfs install
git lfs pull
```

Do not treat small Git LFS pointer text files as actual PNG/MP4 media. The PNGs
are lossless uint16 measurements; the MP4s contain RGB. Other dataset files are
stored directly in Git. Download this whole folder, including timing and camera
calibration, rather than only its videos.

## Episode directions

| Episode number | Stored index | Cube start | Frame layout |
|---|---|---|---|
| 1-2 | 0-1 | Between robot and frame | A |
| 3-4 | 2-3 | External-image left of frame | B |
| 5-6 | 4-5 | External-image right of frame | C |
| 7-8 | 6-7 | Beyond frame, away from robot | D |

Left/right use the external-camera image. Frame layouts are operator labels,
not measured coordinates. Actual start poses and operator success confirmations
are saved in `episode_notes.json`; manual starting poses were not constrained
to an exact numerical HOME target. No media, positions or labels were changed
while preparing this Git upload.

## Data layout

- `data/`, `meta/`, `videos/`: LeRobot data, episode metadata and both RGB streams.
- `depth/external_raw/episode_NNNNNN/frame_NNNNNN.png`: native uint16 depth.
- `depth/external_aligned/episode_NNNNNN/frame_NNNNNN.png`: uint16 depth aligned to RGB.
- `timing/episode_NNNNNN.jsonl`: robot vectors, actual times, paired camera frame
  identifiers, depth paths and decoded-pixel SHA-256 checksums.
- `camera_calibration.json`: actual depth scale, camera intrinsics, depth-to-color
  extrinsics and device/profile information.
- `collection_config.json`, `start_pose.json`, `episode_notes.json`: collection
  settings, initial reference and per-episode notes.

Vector order is shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll,
gripper. Five angles use degrees; gripper uses 0-100. `action` is the final sent
target, not an acknowledgement that the motor reached it. LeRobot timestamps
are nominal frame times; actual timing is in the JSONL sidecars.

Load PNGs with `cv2.imread(path, cv2.IMREAD_UNCHANGED)`. For valid pixels:
`depth_metres = uint16_value * depth_scale_m_per_unit`. Zero is invalid depth.
Use the saved scale rather than assuming a unit. The LeRobot feature
`observation.depth.external.frame_index` and timing rows link the PNGs; the normal
RGB loader does not automatically return a depth tensor. Device clocks and host
clocks are separate; streams are not hardware-synchronized with the robot/wrist.

## Validate after downloading

In the LeRobot environment, from the repository root:

```powershell
python -X utf8 teleop/validate_depth_dataset.py teleop/datasets/so101_rgbd_eight_01
```

The validation checks robot data and timestamps, RGB video frames, every depth
PNG's type/size/checksum, RGB/depth pairing, episode coverage and settling tails.
Physical task success and direction placement additionally require video review.
