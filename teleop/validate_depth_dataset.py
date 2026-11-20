"""Check RGB LeRobot data plus every lossless depth frame, link and checksum."""

import argparse
import json
import math
from pathlib import Path

from rgbd_capture import DEPTH_INDEX, pixel_hash


def validate(root, decode_videos=True, sample=False):
    import cv2
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from validate_dataset import validate as validate_rgb
    root = Path(root).resolve()
    cfg = json.loads((root / "collection_config.json").read_text())
    if cfg.get("collection_workflow") != "rgbd_manual":
        raise ValueError("Not a depth-enabled recording")
    calibration = json.loads((root / "camera_calibration.json").read_text())
    scale = calibration["depth_scale_m_per_unit"]
    if not math.isfinite(scale) or scale <= 0 or calibration["depth_dtype"] != "uint16":
        raise ValueError("Invalid depth units/storage metadata")
    if calibration["serial_number"] != cfg["external_serial"] or calibration["alignment_target"] != "color":
        raise ValueError("Depth camera identity/alignment metadata mismatch")
    for key in ("color_intrinsics", "native_depth_intrinsics", "aligned_depth_intrinsics"):
        intr = calibration[key]
        if any(not math.isfinite(intr[n]) or intr[n] <= 0 for n in ("fx", "fy", "width", "height")):
            raise ValueError("Invalid camera intrinsics")
    extr = calibration["depth_to_color_extrinsics"]
    if len(extr["rotation"]) != 9 or len(extr["translation_m"]) != 3 or not np.isfinite(extr["rotation"] + extr["translation_m"]).all():
        raise ValueError("Invalid camera extrinsics")
    report = validate_rgb(root, decode_videos=decode_videos, sample=sample)
    table = pa.concat_tables([pq.read_table(p) for p in sorted((root / "data").rglob("*.parquet"))]).to_pydict()
    if DEPTH_INDEX not in table:
        raise ValueError("LeRobot depth-frame index is missing")
    notes = json.loads((root / "episode_notes.json").read_text())
    expected_paths = set()
    index_lookup = {(int(ep), int(frame)): i for i, (ep, frame) in enumerate(zip(table["episode_index"], table["frame_index"]))}
    depth_summary = {"raw_frames": 0, "aligned_frames": 0, "depth_scale_m_per_unit": scale,
                     "repeated_depth_buffers": 0, "aligned_valid_fraction_mean": 0.0}
    valid_fractions = []
    for note in notes:
        ep = note["episode_index"]
        rows = [json.loads(s) for s in (root / "timing" / f"episode_{ep:06d}.jsonl").read_text().splitlines()]
        previous_depth = None
        for frame, row in enumerate(rows):
            depth = row["depth"]
            cameras = row["cameras"]
            rgb_meta, depth_meta = cameras["external"], cameras["external_depth"]
            if depth["episode_index"] != ep or depth["frame_index"] != frame:
                raise ValueError("Depth episode/frame link mismatch")
            saved_index = np.asarray(table[DEPTH_INDEX][index_lookup[(ep, frame)]]).reshape(-1)
            if saved_index.size != 1 or int(saved_index[0]) != frame:
                raise ValueError("LeRobot depth index differs from sidecar")
            if depth["paired_color_frame_number"] != rgb_meta["device_frame_number"] or \
               depth_meta["paired_color_frame_number"] != rgb_meta["device_frame_number"]:
                raise ValueError("RGB/depth pairing mismatch")
            if depth["device_frame_number"] != depth_meta["device_frame_number"] or \
               depth_meta["aligned_device_frame_number"] != depth_meta["device_frame_number"]:
                raise ValueError("Native/aligned depth pairing mismatch")
            if rgb_meta["host_buffer_ready_ns"] != depth_meta["host_buffer_ready_ns"]:
                raise ValueError("RGB/depth buffers were not captured atomically")
            if not math.isfinite(depth_meta["device_timestamp_ms"]) or not depth_meta["device_timestamp_domain"]:
                raise ValueError("Missing depth device timing")
            depth_summary["repeated_depth_buffers"] += int(previous_depth == depth_meta["device_frame_number"])
            previous_depth = depth_meta["device_frame_number"]
            for kind, intr_key in (("raw", "native_depth_intrinsics"), ("aligned", "aligned_depth_intrinsics")):
                relative = Path("depth") / ("external_" + kind) / f"episode_{ep:06d}" / f"frame_{frame:06d}.png"
                if depth[kind + "_path"] != relative.as_posix():
                    raise ValueError("Unexpected depth file path")
                path = (root / relative).resolve()
                if not path.is_relative_to(root):
                    raise ValueError("Depth path escapes dataset")
                array = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                intr = calibration[intr_key]
                if array is None or array.dtype != np.uint16 or array.shape != (intr["height"], intr["width"]):
                    raise ValueError(f"Missing/invalid 16-bit depth image: {relative}")
                if pixel_hash(array) != depth[kind + "_pixel_sha256"]:
                    raise ValueError(f"Depth pixel checksum mismatch: {relative}")
                fraction = float(np.count_nonzero(array) / array.size)
                saved_fraction = depth_meta["valid_" + kind + "_fraction"]
                if not math.isclose(fraction, saved_fraction, abs_tol=1e-8):
                    raise ValueError("Depth valid-pixel metadata differs from saved pixels")
                if kind == "aligned":
                    valid_fractions.append(fraction)
                expected_paths.add(path)
                depth_summary[kind + "_frames"] += 1
    actual_paths = {p.resolve() for p in (root / "depth").rglob("*.png")}
    if actual_paths != expected_paths:
        raise ValueError("Extra or missing depth files")
    if not any(f > 0 for f in valid_fractions):
        raise ValueError("All aligned depth pixels are invalid")
    depth_summary["aligned_valid_fraction_mean"] = float(np.mean(valid_fractions))
    report["depth"] = depth_summary
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--skip-video-decode", action="store_true")
    args = parser.parse_args()
    print(json.dumps(validate(args.root, not args.skip_video_decode, args.sample), indent=2))
