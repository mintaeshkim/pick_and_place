"""Paired RealSense RGB/depth capture and bounded, lossless depth storage."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import shutil
import time


DEPTH_INDEX = "observation.depth.external.frame_index"


def pixel_hash(array):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<u2").tobytes()).hexdigest()


def snapshot_rgbd(camera):
    """Copy one complete published bundle, never independently sampled streams."""
    with camera.frame_lock:
        bundle = camera.latest_rgbd
        if bundle is None:
            raise RuntimeError("RealSense has not produced a paired RGB/depth frame")
        result = {k: bundle[k].copy() for k in ("rgb", "raw", "aligned")}
        result["rgb_metadata"] = dict(bundle["rgb_metadata"])
        result["depth_metadata"] = dict(bundle["depth_metadata"])
        stamp = bundle["host_buffer_ready_ns"]
    age = (time.perf_counter_ns() - stamp) / 1e9
    if age < 0 or age > 0.5:
        raise RuntimeError(f"RGB/depth bundle is stale or invalid: {age:.3f}s; last camera error: "
                           f"{getattr(camera, 'read_error', None)}")
    return result


def create_rgbd_camera(config, depth_size):
    """Subclass the local backend without changing existing RGB recorders."""
    import numpy as np
    import pyrealsense2 as rs
    from lerobot.cameras.realsense.camera_realsense import RealSenseCamera

    def frame_metadata(frame):
        return {"device_timestamp_ms": frame.get_timestamp(),
                "device_timestamp_domain": str(frame.get_frame_timestamp_domain()),
                "device_frame_number": frame.get_frame_number()}

    def intrinsics(profile):
        i = profile.as_video_stream_profile().get_intrinsics()
        return {"width": i.width, "height": i.height, "fx": i.fx, "fy": i.fy,
                "ppx": i.ppx, "ppy": i.ppy, "distortion_model": str(i.model),
                "coeffs": list(i.coeffs)}

    class RGBDCamera(RealSenseCamera):
        def __init__(self):
            super().__init__(config)
            if self.rotation is not None:
                raise ValueError("RGBD capture requires unrotated images for saved camera calibration")
            self.latest_rgbd = None
            self.camera_calibration = None
            self.read_error = None
            self.aligner = rs.align(rs.stream.color)

        def _configure_rs_pipeline_config(self, rs_config):
            rs_config.enable_device(self.serial_number)
            rs_config.enable_stream(rs.stream.color, self.capture_width, self.capture_height,
                                    rs.format.rgb8, self.fps)
            rs_config.enable_stream(rs.stream.depth, *depth_size, rs.format.z16, self.fps)

        def _configure_capture_settings(self):
            super()._configure_capture_settings()
            profile = self.rs_profile
            color = profile.get_stream(rs.stream.color).as_video_stream_profile()
            depth = profile.get_stream(rs.stream.depth).as_video_stream_profile()
            if (color.width(), color.height(), color.fps()) != (config.width, config.height, config.fps):
                raise RuntimeError("RealSense RGB mode differs from requested mode")
            if (depth.width(), depth.height(), depth.fps()) != (*depth_size, config.fps):
                raise RuntimeError("RealSense depth mode differs from requested mode")
            device = profile.get_device()
            usb = device.get_info(rs.camera_info.usb_type_descriptor)
            if not usb.startswith("3"):
                raise RuntimeError(f"RGBD profile requires a USB 3 connection; camera reports USB {usb}")
            scale = device.first_depth_sensor().get_depth_scale()
            if not math.isfinite(scale) or scale <= 0:
                raise RuntimeError("Invalid RealSense depth scale")
            ex = depth.get_extrinsics_to(color)
            self.camera_calibration = {
                "serial_number": self.serial_number, "usb_type_descriptor": usb,
                "firmware_version": device.get_info(rs.camera_info.firmware_version),
                "fps": config.fps, "depth_format": "Z16", "depth_dtype": "uint16",
                "depth_scale_m_per_unit": scale, "invalid_depth_value": 0,
                "color_intrinsics": intrinsics(color), "native_depth_intrinsics": intrinsics(depth),
                "depth_to_color_extrinsics": {"rotation": list(ex.rotation),
                    "rotation_storage": "column-major", "translation_m": list(ex.translation)},
                "alignment_target": "color", "depth_storage": "lossless_16_bit_png",
            }

        def _read_loop(self):
            stop = self.stop_event
            self.latest_rgbd = None
            self.read_error = None
            failures = 0
            while not stop.is_set():
                try:
                    frames = self._read_from_hardware()
                    native = frames.get_depth_frame()
                    color = frames.get_color_frame()
                    if not native or not color:
                        raise RuntimeError("Incomplete RGB/depth frameset")
                    paired = self.aligner.process(frames)
                    aligned = paired.get_depth_frame()
                    if not aligned:
                        raise RuntimeError("Depth-to-color alignment produced no frame")
                    rgb = np.asanyarray(color.get_data()).copy()
                    raw = np.asanyarray(native.get_data()).copy()
                    aligned_image = np.asanyarray(aligned.get_data()).copy()
                    if raw.dtype != np.uint16 or aligned_image.dtype != np.uint16:
                        raise RuntimeError("RealSense depth is not uint16")
                    if aligned_image.shape != rgb.shape[:2]:
                        raise RuntimeError("Aligned depth shape differs from RGB")
                    stamp = time.perf_counter_ns()
                    rgb_meta = frame_metadata(color)
                    depth_meta = frame_metadata(native)
                    aligned_meta = frame_metadata(aligned)
                    if aligned_meta["device_frame_number"] != depth_meta["device_frame_number"]:
                        raise RuntimeError("Aligned/native depth frame numbers differ")
                    rgb_meta["host_buffer_ready_ns"] = stamp
                    depth_meta.update(host_buffer_ready_ns=stamp,
                        paired_color_frame_number=rgb_meta["device_frame_number"],
                        aligned_device_frame_number=aligned_meta["device_frame_number"],
                        valid_raw_fraction=float(np.count_nonzero(raw) / raw.size),
                        valid_aligned_fraction=float(np.count_nonzero(aligned_image) / aligned_image.size))
                    bundle = {"rgb": rgb, "raw": raw, "aligned": aligned_image,
                        "rgb_metadata": rgb_meta, "depth_metadata": depth_meta,
                        "host_buffer_ready_ns": stamp}
                    with self.frame_lock:
                        if stop.is_set():
                            break
                        self.latest_rgbd = bundle
                        self.latest_color_frame = rgb
                        self.latest_depth_frame = raw[..., None]
                        self.latest_rgb_metadata = rgb_meta
                        self.latest_timestamp = stamp / 1e9
                        self.camera_calibration["aligned_depth_intrinsics"] = intrinsics(aligned.profile)
                    self.new_frame_event.set()
                    failures = 0
                except Exception as error:
                    self.read_error = str(error)
                    failures += 1
                    if failures >= 10:
                        return
                    stop.wait(0.01)

    return RGBDCamera()


class DepthWriter:
    """Bounded background PNG writes; failures stop collection rather than drop depth."""
    def __init__(self, root, workers=2, max_pending=16):
        self.root = Path(root).resolve()
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="depth-png")
        self.pending = []
        self.max_pending = max_pending
        self.episode = None

    def enqueue(self, episode, frame, arrays, metadata):
        if self.episode is not None and self.episode != episode and self.pending:
            raise RuntimeError("Flush previous episode before starting another depth episode")
        self.episode = episode
        remaining = []
        for future in self.pending:
            if future.done():
                future.result()
            else:
                remaining.append(future)
        self.pending = remaining
        if len(self.pending) >= self.max_pending:
            raise RuntimeError("Depth disk writer cannot keep up; stop and lower recording FPS")
        metadata["frame_index"] = frame
        metadata["episode_index"] = episode
        for kind in ("raw", "aligned"):
            path = Path("depth") / ("external_" + kind) / f"episode_{episode:06d}" / f"frame_{frame:06d}.png"
            metadata[kind + "_path"] = path.as_posix()
        self.pending.append(self.pool.submit(self._save, arrays, metadata))

    def _save(self, arrays, metadata):
        import cv2
        import numpy as np
        for kind in ("raw", "aligned"):
            array = arrays[kind]
            if array.dtype != np.uint16 or array.ndim != 2:
                raise ValueError("Depth must be a 2D uint16 array")
            path = self.root / metadata[kind + "_path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(path), array, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(f"Failed writing depth: {path}")
            metadata[kind + "_pixel_sha256"] = pixel_hash(array)

    def flush(self):
        pending, self.pending = self.pending, []
        first_error = None
        for future in pending:
            try:
                future.result()
            except Exception as error:
                first_error = first_error or error
        if first_error:
            raise first_error

    def discard_episode(self, episode):
        self.flush()
        for kind in ("raw", "aligned"):
            parent = self.root / "depth" / ("external_" + kind)
            path = parent / f"episode_{episode:06d}"
            if path.resolve().parent != parent.resolve() or not path.resolve().is_relative_to(self.root):
                raise RuntimeError("Refusing to delete depth outside this episode")
            if path.exists():
                shutil.rmtree(path)

    def close(self):
        try:
            self.flush()
        finally:
            self.pool.shutdown(wait=True)
