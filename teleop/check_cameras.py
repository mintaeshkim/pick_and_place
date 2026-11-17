"""Camera-only simultaneous RGB check. Does not import or connect robot drivers."""

import argparse
import json
from pathlib import Path
import sys
import time

from collect import HERE, camera_size, load_config, snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "collection_config.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg["wrist_index"] is None or cfg["external_serial"].startswith("SET_"):
        raise ValueError("Set camera identities before checking cameras")
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(HERE / "lerobot" / "src"))
    import cv2
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
    from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig
    from lerobot.cameras.realsense.camera_realsense import RealSenseCamera

    ww, wh = camera_size(cfg, "wrist")
    ew, eh = camera_size(cfg, "external")
    cameras = {
        "wrist": OpenCVCamera(OpenCVCameraConfig(index_or_path=cfg["wrist_index"],
            width=ww, height=wh, fps=cfg["fps"], fourcc="MJPG", backend=cfg.get("wrist_backend", 0))),
        "external": RealSenseCamera(RealSenseCameraConfig(serial_number_or_name=cfg["external_serial"],
            width=ew, height=eh, fps=cfg["fps"], use_rgb=True, use_depth=False)),
    }
    seen = {name: set() for name in cameras}
    latest = {}
    try:
        for camera in cameras.values():
            camera.connect()
        start = time.perf_counter()
        while time.perf_counter() - start < 3:
            for name, camera in cameras.items():
                image, metadata = snapshot(camera, name == "external")
                width, height = camera_size(cfg, name)
                if image.shape != (height, width, 3):
                    raise ValueError(f"Unexpected {name} image shape: {image.shape}")
                seen[name].add(metadata["host_buffer_ready_ns"])
                latest[name] = image, metadata
            time.sleep(0.005)
        duration = time.perf_counter() - start
        report = {}
        for name, (image, metadata) in latest.items():
            if not cv2.imwrite(str(args.output / f"{name}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                raise OSError("Failed to save camera preview")
            report[name] = {"shape": list(image.shape), "requested_fps": cfg["fps"],
                "unique_buffer_frames_observed": len(seen[name]), "test_duration_s": duration,
                "observed_buffer_fps": len(seen[name]) / duration, "last_frame_metadata": metadata}
            if len(seen[name]) < 2:
                raise RuntimeError(f"{name} camera did not update")
        (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    finally:
        for camera in cameras.values():
            if camera.is_connected:
                camera.disconnect()


if __name__ == "__main__":
    main()
