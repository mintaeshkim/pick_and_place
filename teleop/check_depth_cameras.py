"""Camera-only test of wrist RGB and paired external RGB/native/aligned depth."""

import json
from pathlib import Path
import sys
import time

from collect import HERE, camera_size, snapshot
from rgbd_capture import DepthWriter, create_rgbd_camera, snapshot_rgbd


def check_cameras(cfg, output, duration_s=5):
    import cv2
    import numpy as np
    sys.path.insert(0, str(HERE / "lerobot" / "src"))
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
    from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    ww, wh = camera_size(cfg, "wrist")
    ew, eh = camera_size(cfg, "external")
    depth = cfg["external_depth"]
    cameras = {
        "wrist": OpenCVCamera(OpenCVCameraConfig(index_or_path=cfg["wrist_index"],
            width=ww, height=wh, fps=cfg["fps"], fourcc="MJPG", backend=cfg.get("wrist_backend", 0))),
        "external": create_rgbd_camera(RealSenseCameraConfig(serial_number_or_name=cfg["external_serial"],
            width=ew, height=eh, fps=cfg["fps"], use_rgb=True, use_depth=True),
            (depth["native_width"], depth["native_height"]))}
    try:
        for camera in cameras.values():
            camera.connect()
        seen = {"wrist": set(), "external_rgb": set(), "external_depth": set()}
        valid = []
        start = time.perf_counter()
        while time.perf_counter() - start < duration_s:
            wrist, wrist_meta = snapshot(cameras["wrist"])
            bundle = snapshot_rgbd(cameras["external"])
            seen["wrist"].add(wrist_meta["host_buffer_ready_ns"])
            seen["external_rgb"].add(bundle["rgb_metadata"]["device_frame_number"])
            seen["external_depth"].add(bundle["depth_metadata"]["device_frame_number"])
            valid.append(bundle["depth_metadata"]["valid_aligned_fraction"])
            time.sleep(0.005)
        elapsed = time.perf_counter() - start
        if any(len(v) < 2 for v in seen.values()):
            raise RuntimeError("A camera stream did not update")
        if not any(v > 0 for v in valid):
            raise RuntimeError("Aligned depth is entirely invalid (all zeros)")
        for name, image in (("wrist", wrist), ("external", bundle["rgb"])):
            if not cv2.imwrite(str(output / (name + "_rgb.png")), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                raise OSError("Could not save RGB preview")
        writer = DepthWriter(output)
        metadata = dict(bundle["depth_metadata"])
        try:
            writer.enqueue(0, 0, {"raw": bundle["raw"], "aligned": bundle["aligned"]}, metadata)
        finally:
            writer.close()
        calibration = cameras["external"].camera_calibration
        metres = bundle["aligned"].astype(np.float32) * calibration["depth_scale_m_per_unit"]
        view = cv2.applyColorMap(np.clip(metres / 2 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        view[bundle["aligned"] == 0] = 0
        cv2.imwrite(str(output / "external_depth_preview.png"), view)
        report = {"duration_s": elapsed, "requested_fps": cfg["fps"],
            "observed_unique_buffer_fps": {k: len(v) / elapsed for k, v in seen.items()},
            "aligned_valid_fraction_mean": float(np.mean(valid)), "last_depth": metadata,
            "camera_calibration": calibration, "mode": "camera-only; no arms connected"}
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        print("Camera check saved to", output)
        return report
    except Exception as error:
        (output / "error.json").write_text(json.dumps({"error": str(error)}, indent=2), encoding="utf-8")
        raise
    finally:
        for camera in cameras.values():
            if camera.is_connected:
                camera.disconnect()
