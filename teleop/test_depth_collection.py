"""Hardware-free RGBD pairing, lossless-storage and real-dataset checks."""

import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

import collect_depth
from rgbd_capture import DEPTH_INDEX, DepthWriter, create_rgbd_camera, pixel_hash, snapshot_rgbd


class DepthCaptureTests(unittest.TestCase):
    def test_uint16_png_preserves_zero_and_full_range_and_reject_cleanup(self):
        import cv2
        import numpy as np
        depth = np.array([[0, 1, 255, 256], [1000, 4096, 32000, 65535]], np.uint16)
        with tempfile.TemporaryDirectory() as tmp:
            writer = DepthWriter(tmp)
            metadata = {}
            try:
                writer.enqueue(0, 0, {"raw": depth, "aligned": depth}, metadata)
                writer.flush()
                for kind in ("raw", "aligned"):
                    actual = cv2.imread(str(Path(tmp) / metadata[kind + "_path"]), cv2.IMREAD_UNCHANGED)
                    np.testing.assert_array_equal(actual, depth)
                    self.assertEqual(actual.dtype, np.uint16)
                    self.assertEqual(metadata[kind + "_pixel_sha256"], pixel_hash(depth))
                writer.discard_episode(0)
                self.assertFalse(list(Path(tmp).rglob("*.png")))
            finally:
                writer.close()

    def test_depth_write_failure_is_propagated(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            writer = DepthWriter(tmp)
            try:
                writer.enqueue(0, 0, {"raw": np.zeros((2, 2), np.float32),
                                      "aligned": np.zeros((2, 2), np.uint16)}, {})
                with self.assertRaisesRegex(ValueError, "uint16"):
                    writer.flush()
            finally:
                writer.close()

    def test_bounded_queue_stops_instead_of_dropping_depth(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            gate = threading.Event()
            writer = DepthWriter(tmp, max_pending=1)
            writer._save = lambda *a: gate.wait(2)
            arrays = {k: np.zeros((2, 2), np.uint16) for k in ("raw", "aligned")}
            try:
                writer.enqueue(0, 0, arrays, {})
                with self.assertRaisesRegex(RuntimeError, "cannot keep up"):
                    writer.enqueue(0, 1, arrays, {})
            finally:
                gate.set()
                writer.close()

    def test_snapshot_is_atomic_copied_and_rejects_stale_bundle(self):
        import numpy as np
        bundle = {k: np.zeros((2, 2), np.uint16) for k in ("rgb", "raw", "aligned")}
        bundle.update(rgb_metadata={"device_frame_number": 9}, depth_metadata={"device_frame_number": 4},
                      host_buffer_ready_ns=time.perf_counter_ns())
        camera = SimpleNamespace(frame_lock=threading.Lock(), latest_rgbd=bundle)
        copied = snapshot_rgbd(camera)
        bundle["raw"][:] = 123
        bundle["rgb_metadata"]["device_frame_number"] = 10
        self.assertEqual(copied["raw"].sum(), 0)
        self.assertEqual(copied["rgb_metadata"]["device_frame_number"], 9)
        bundle["host_buffer_ready_ns"] -= 1_000_000_000
        with self.assertRaisesRegex(RuntimeError, "stale"):
            snapshot_rgbd(camera)

    def test_backend_publishes_one_frameset_with_alignment_metadata(self):
        import numpy as np
        sys.path.insert(0, str(collect_depth.HERE / "lerobot" / "src"))
        from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig
        camera = create_rgbd_camera(RealSenseCameraConfig(serial_number_or_name="123", width=8,
            height=4, fps=30, use_rgb=True, use_depth=True), (4, 2))
        camera.stop_event = threading.Event()
        camera.new_frame_event = SimpleNamespace(set=camera.stop_event.set)
        camera.camera_calibration = {}
        i = SimpleNamespace(width=8, height=4, fx=100, fy=100, ppx=4, ppy=2, model="none", coeffs=[0]*5)
        profile = SimpleNamespace(as_video_stream_profile=lambda: SimpleNamespace(get_intrinsics=lambda: i))
        def frame(array, number):
            return SimpleNamespace(get_data=lambda: array, get_timestamp=lambda: number * 33.3,
                get_frame_timestamp_domain=lambda: "hardware_clock", get_frame_number=lambda: number,
                profile=profile)
        rgb = np.full((4, 8, 3), 120, np.uint8)
        raw = np.full((2, 4), 1200, np.uint16)
        aligned = np.full((4, 8), 1200, np.uint16)
        native_frame = frame(raw, 7)
        camera._read_from_hardware = lambda: SimpleNamespace(get_depth_frame=lambda: native_frame,
                                                            get_color_frame=lambda: frame(rgb, 20))
        camera.aligner = SimpleNamespace(process=lambda f: SimpleNamespace(get_depth_frame=lambda: frame(aligned, 7)))
        camera._read_loop()
        result = snapshot_rgbd(camera)
        self.assertEqual(result["depth_metadata"]["device_frame_number"], 7)
        self.assertEqual(result["depth_metadata"]["paired_color_frame_number"], 20)
        self.assertEqual(result["rgb_metadata"]["host_buffer_ready_ns"], result["depth_metadata"]["host_buffer_ready_ns"])
        raw[:] = 0
        self.assertTrue((result["raw"] == 1200).all())
        self.assertEqual(camera.camera_calibration["aligned_depth_intrinsics"]["width"], 8)

    def test_sample_plan_uses_manual_enter_and_does_not_change_original_config(self):
        path = collect_depth.HERE / "collection_config.json"
        before = path.read_text()
        args = SimpleNamespace(config=path, record=False, sample=True, resume=False, output=None,
                               depth_width=640, depth_height=480, fps=None)
        cfg = collect_depth.build_config(args)
        self.assertTrue(cfg["scene_ready_gate"])
        self.assertFalse(cfg["auto_home_on_start"])
        self.assertEqual(cfg["external_depth"]["storage"], "lossless_uint16_png")
        self.assertEqual(cfg["collection_limit"], 1)
        self.assertEqual(path.read_text(), before)

    def test_robot_sample_sends_action_and_keeps_rgb_depth_pair(self):
        import numpy as np
        stamp = time.perf_counter_ns()
        raw = np.full((2,4), 65000, np.uint16)
        bundle = {"rgb": np.zeros((4,8,3), np.uint8), "raw": raw,
            "aligned": np.full((4,8),65000,np.uint16), "host_buffer_ready_ns": stamp,
            "rgb_metadata": {"device_frame_number":20,"host_buffer_ready_ns":stamp},
            "depth_metadata": {"device_frame_number":7,"paired_color_frame_number":20,"host_buffer_ready_ns":stamp}}
        wrist = SimpleNamespace(frame_lock=threading.Lock(), latest_frame=np.zeros((4,8,3),np.uint8),
                                latest_timestamp=stamp/1e9)
        external = SimpleNamespace(frame_lock=threading.Lock(), latest_rgbd=bundle)
        robot = SimpleNamespace(cameras={"wrist":wrist,"external":external},
            config=SimpleNamespace(num_read_retries=2), wrist_offset_deg=0,
            bus=SimpleNamespace(sync_read=lambda *a,**kw:dict.fromkeys(collect_depth.JOINTS,0)),
            send_action=lambda action:{k:min(v,5) for k,v in action.items()})
        leader=SimpleNamespace(get_action=lambda:{n+".pos":20 for n in collect_depth.JOINTS})
        sample=collect_depth.capture_sample(robot,leader)
        self.assertEqual(sample["sent"],[5]*6)
        self.assertEqual(sample["requested"],[20]*6)
        self.assertEqual(sample["depth"]["device_frame_number"],7)
        self.assertEqual(sample["depth"]["paired_color_frame_number"],20)
        self.assertTrue((sample["depth_arrays"]["raw"]==65000).all())
        self.assertLessEqual(sample["times"]["command_send_end_ns"],sample["times"]["camera_snapshot_end_ns"])


class DepthDatasetTests(unittest.TestCase):
    def test_real_rgbd_dataset_and_tamper_detection(self):
        import cv2
        import numpy as np
        sys.path.insert(0, str(collect_depth.HERE / "lerobot" / "src"))
        from lerobot.datasets import LeRobotDataset
        from lerobot.configs.video import VideoEncoderConfig
        from validate_depth_dataset import validate
        cfg = collect_depth.load_config(collect_depth.HERE / "collection_config.json")
        cfg.update(fps=2, width=64, height=48, start_pose=None, start_pose_policy="manual",
            collection_mode="sample", collection_limit=1, collection_workflow="rgbd_manual",
            camera_sizes={"wrist": [64, 36], "external": [64, 48]})
        intr = {"width": 64, "height": 48, "fx": 100, "fy": 100, "ppx": 32, "ppy": 24,
                "distortion_model": "none", "coeffs": [0]*5}
        calibration = {"serial_number": cfg["external_serial"], "depth_scale_m_per_unit": 0.00025,
            "depth_dtype": "uint16", "alignment_target": "color", "color_intrinsics": intr,
            "native_depth_intrinsics": intr, "aligned_depth_intrinsics": intr,
            "depth_to_color_extrinsics": {"rotation": [1,0,0,0,1,0,0,0,1], "translation_m": [0,0,0]}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "rgbd"
            dataset = LeRobotDataset.create("local/rgbd_test", 2, root=root, robot_type="so101_follower",
                features=collect_depth.make_features(cfg), use_videos=True, image_writer_threads=2,
                streaming_encoding=False, rgb_encoder=VideoEncoderConfig(vcodec="h264", preset="fast", crf=18))
            writer = DepthWriter(root)
            rows = []
            base = 10_000_000_000
            try:
                for frame in range(3):
                    t = base + frame * 500_000_000
                    raw = (np.arange(48*64, dtype=np.uint16).reshape(48,64) * 17)
                    raw[0,0] = 0; raw[0,1] = 65535
                    fraction = float(np.count_nonzero(raw) / raw.size)
                    rgb_meta = {"host_buffer_ready_ns": t-5, "device_frame_number": frame+200,
                                "device_timestamp_ms": frame*500., "device_timestamp_domain": "hardware_clock"}
                    depth_meta = dict(rgb_meta, device_frame_number=frame+100, paired_color_frame_number=frame+200,
                        aligned_device_frame_number=frame+100, valid_raw_fraction=fraction, valid_aligned_fraction=fraction)
                    row = {"episode_index": 0, "frame_index": frame, "state": [0]*6,
                        "requested": [20]*6, "sent": [5]*6,
                        "times": {"host_unix_ns": 1_800_000_000_000_000_000+t,
                            "state_read_start_ns": t, "state_read_end_ns": t+1,
                            "command_send_start_ns": t+3, "command_send_end_ns": t+4, "camera_snapshot_end_ns": t+6},
                        "cameras": {"wrist": dict(rgb_meta), "external": dict(rgb_meta), "external_depth": depth_meta},
                        "depth": {"device_frame_number": frame+100, "paired_color_frame_number": frame+200}}
                    writer.enqueue(0, frame, {"raw": raw, "aligned": raw.copy()}, row["depth"])
                    dataset.add_frame({"observation.state": np.zeros(6,np.float32),
                        "action": np.full(6,5,np.float32), "action.requested": np.full(6,20,np.float32),
                        DEPTH_INDEX: np.array([frame],np.int64),
                        "observation.images.wrist": np.full((36,64,3),80,np.uint8),
                        "observation.images.external": np.full((48,64,3),120,np.uint8), "task": "offline RGBD test"})
                    rows.append(row)
                writer.flush()
                dataset.save_episode(parallel_encoding=False)
            finally:
                writer.close(); dataset.finalize()
            (root/"collection_config.json").write_text(json.dumps(cfg))
            (root/"camera_calibration.json").write_text(json.dumps(calibration))
            (root/"start_pose.json").write_text(json.dumps({"pose": [0]*6}))
            (root/"episode_notes.json").write_text(json.dumps([{"episode_index":0, **cfg["episodes"][0],
                "frames":3, "success":True, "tail_confirmed":True, "settled_mark_ns":base, "start_pose":[0]*6}]))
            (root/"timing").mkdir()
            timing_path=root/"timing/episode_000000.jsonl"
            timing_path.write_text("".join(json.dumps(r)+"\n" for r in rows))
            report=validate(root,sample=True)
            self.assertEqual(report["depth"]["aligned_frames"],3)
            self.assertEqual(report["depth"]["raw_frames"],3)
            self.assertEqual(report["depth"]["depth_scale_m_per_unit"],0.00025)
            path=root/rows[0]["depth"]["raw_path"]
            original=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
            changed=original.copy();changed[0,1]=65534
            cv2.imwrite(str(path),changed)
            with self.assertRaisesRegex(ValueError,"checksum mismatch"):
                validate(root,decode_videos=False,sample=True)
            cv2.imwrite(str(path),original)
            rows[0]["depth"]["paired_color_frame_number"]=-1
            timing_path.write_text("".join(json.dumps(r)+"\n" for r in rows))
            with self.assertRaisesRegex(ValueError,"pairing mismatch"):
                validate(root,decode_videos=False,sample=True)


if __name__ == "__main__":
    unittest.main()
