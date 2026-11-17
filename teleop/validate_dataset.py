"""Offline structural validation of an eight-episode teleop dataset and its timing."""

import argparse
from collections import Counter
import json
from pathlib import Path

from collect import DIRECTIONS, camera_size, check_pose


def validate(root, decode_videos=True, sample=False):
    import numpy as np
    import pyarrow.parquet as pq

    root = Path(root)
    cfg = json.loads((root / "collection_config.json").read_text())
    notes = json.loads((root / "episode_notes.json").read_text())
    reference = json.loads((root / "start_pose.json").read_text())["pose"]
    if cfg.get("start_pose") is not None and not np.allclose(reference, cfg["start_pose"]):
        raise ValueError("Saved reference pose differs from configured starting target")
    expected = 1 if sample else 8
    if sample and (cfg.get("collection_mode") != "sample" or cfg.get("collection_limit") != 1):
        raise ValueError("--sample requires a dataset collected in one-episode sample mode")
    if len(notes) != expected:
        raise ValueError(f"Expected {expected} accepted episodes")
    if not sample and Counter(n["direction"] for n in notes) != Counter({d: 2 for d in DIRECTIONS}):
        raise ValueError("Need eight accepted episodes: two per direction")
    if [n["episode_index"] for n in notes] != list(range(expected)):
        raise ValueError("Episode notes are missing or duplicated")
    for note, plan in zip(notes, cfg["episodes"][:expected], strict=True):
        if any(note[key] != plan[key] for key in ("direction", "frame_layout")):
            raise ValueError("Episode notes do not match collection plan")
    if not sample and len({n["frame_layout"] for n in notes}) < 2:
        raise ValueError("Multiple frame layouts required")
    tables = [pq.read_table(p) for p in sorted((root / "data").rglob("*.parquet"))]
    if not tables:
        raise ValueError("No saved LeRobot data")
    import pyarrow as pa
    table = pa.concat_tables(tables).to_pydict()
    if set(table["episode_index"]) != set(range(expected)):
        raise ValueError("Saved data episode indices do not match notes")
    summary = {"episodes": expected, "mode": "sample" if sample else "eight-success",
               "frames": len(table["episode_index"]), "timing": [], "videos": {}}
    for note in notes:
        ep = note["episode_index"]
        if not note["success"] or not note["tail_confirmed"]:
            raise ValueError(f"Episode {ep} not operator-accepted")
        rows = [json.loads(line) for line in (root / "timing" / f"episode_{ep:06d}.jsonl").read_text().splitlines()]
        indices = sorted((i for i, e in enumerate(table["episode_index"]) if e == ep),
                         key=lambda i: table["frame_index"][i])
        if len(rows) != note["frames"] or len(indices) != len(rows) or not rows:
            raise ValueError(f"Episode {ep} frame/timing count mismatch")
        episode_reference = note["start_pose"] if cfg.get("start_pose_policy") == "manual" else reference
        if not check_pose(rows[0]["state"], episode_reference, cfg["start_joint_tolerance_deg"], cfg["start_gripper_tolerance"]):
            raise ValueError(f"Episode {ep} starts outside reference tolerance")
        previous = -1
        repeated = {"wrist": 0, "external": 0}
        last_camera = {}
        for frame, (row, i) in enumerate(zip(rows, indices, strict=True)):
            if row["episode_index"] != ep or row["frame_index"] != frame or table["frame_index"][i] != frame:
                raise ValueError("Sidecar and LeRobot frame indices differ")
            t = row["times"]
            if not previous < t["state_read_start_ns"] <= t["state_read_end_ns"] <= t["command_send_start_ns"] <= t["command_send_end_ns"]:
                raise ValueError("Invalid actual host timestamp ordering")
            previous = t["state_read_start_ns"]
            for field, key in (("observation.state", "state"), ("action", "sent"), ("action.requested", "requested")):
                if not np.allclose(table[field][i], row[key], atol=1e-5, rtol=1e-5):
                    raise ValueError(f"{field} differs from timing sidecar")
                if not np.isfinite(row[key]).all():
                    raise ValueError("Nonfinite robot values")
            for camera in ("wrist", "external"):
                stamp = row["cameras"][camera]["host_buffer_ready_ns"]
                snapshot_end = t.get("camera_snapshot_end_ns", t["command_send_start_ns"])
                if not 0 <= snapshot_end - stamp <= 1_000_000_000:
                    raise ValueError(f"Invalid/stale {camera} frame timestamp")
                repeated[camera] += int(last_camera.get(camera) == stamp)
                last_camera[camera] = stamp
            for field in ("device_timestamp_ms", "device_frame_number", "device_timestamp_domain"):
                if field not in row["cameras"]["external"]:
                    raise ValueError("Missing RealSense device timing")
        tail = (rows[-1]["times"]["state_read_start_ns"] - note["settled_mark_ns"]) / 1e9
        if tail < cfg["settle_tail_s"]:
            raise ValueError(f"Episode {ep} final tail too short")
        summary["timing"].append({"episode": ep, "tail_s": tail, "repeated_camera_frames": repeated})
    for camera in ("wrist", "external"):
        width, height = camera_size(cfg, camera)
        files = sorted((root / "videos" / f"observation.images.{camera}").rglob("*.mp4"))
        if not files:
            raise ValueError(f"Missing {camera} videos")
        count = 0
        if decode_videos:
            import cv2
            for path in files:
                cap = cv2.VideoCapture(str(path))
                try:
                    while True:
                        ok, image = cap.read()
                        if not ok:
                            break
                        if image.shape[:2] != (height, width):
                            raise ValueError(f"Video dimensions differ: {path}")
                        count += 1
                finally:
                    cap.release()
            if count != summary["frames"]:
                raise ValueError(f"{camera} decoded video count {count} != data count {summary['frames']}")
        summary["videos"][camera] = {"files": len(files), "decoded_frames": count if decode_videos else None}
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--skip-video-decode", action="store_true")
    parser.add_argument("--sample", action="store_true", help="Validate a one-episode sample instead of eight successes")
    args = parser.parse_args()
    print(json.dumps(validate(args.root, not args.skip_video_decode, sample=args.sample), indent=2))
