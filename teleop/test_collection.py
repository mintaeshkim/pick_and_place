"""Offline tests: no physical devices or network required."""

import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

import collect


class CollectorTests(unittest.TestCase):
    def test_wrist_alignment_changes_sent_target_without_changing_leader(self):
        leader = {n + ".pos": 0.0 for n in collect.JOINTS}
        leader["wrist_roll.pos"] = 90.0
        mapped = collect.map_leader_action(leader, -90)
        self.assertEqual(mapped["wrist_roll.pos"], 0.0)
        self.assertEqual(leader["wrist_roll.pos"], 90.0)
        self.assertTrue(all(mapped[n + ".pos"] == leader[n + ".pos"]
                            for n in collect.JOINTS if n != "wrist_roll"))
        with self.assertRaisesRegex(ValueError, "outside"):
            collect.map_leader_action(dict(leader, **{"wrist_roll.pos": -100}), -90)

    def test_offline_plan_allows_placeholders_but_record_rejects_them(self):
        cfg = collect.load_config(collect.HERE / "collection_config.json")
        self.assertEqual(len(cfg["episodes"]), 8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            cfg["follower_port"] = "SET_FOLLOWER_PORT"
            path.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, "follower_port"):
                collect.load_config(path, hardware=True)
            cfg["episodes"][0]["direction"] = "right"
            path.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, "two successful"):
                collect.load_config(path)

    def test_pose_gate_uses_separate_gripper_units(self):
        self.assertTrue(collect.check_pose([0]*5 + [34], [0]*5 + [30], 3, 5))
        self.assertFalse(collect.check_pose([4]*5 + [30], [0]*5 + [30], 3, 5))

    def test_configured_start_pose_rejects_wrong_shape_and_gripper_units(self):
        cfg = collect.load_config(collect.HERE / "collection_config.json")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            for pose in ([0]*5, [0]*5 + [101], [float("nan")]*6):
                cfg["start_pose"] = pose
                path.write_text(json.dumps(cfg))
                with self.assertRaisesRegex(ValueError, "start_pose"):
                    collect.load_config(path)

    def test_camera_sizes_match_schema_and_legacy_fallback(self):
        cfg = collect.load_config(collect.HERE / "collection_config.json")
        self.assertEqual(collect.make_features(cfg)["observation.images.external"]["shape"], (480, 640, 3))
        self.assertEqual(collect.make_features(cfg)["observation.images.wrist"]["shape"], (360, 640, 3))
        cfg.pop("camera_sizes")
        self.assertEqual(collect.camera_size(cfg, "external"), (640, 360))

    def test_sample_records_clipped_command_and_coherent_camera_metadata(self):
        import numpy as np
        image = np.zeros((4, 8, 3), np.uint8)
        stamp = time.perf_counter()
        cam = lambda: SimpleNamespace(frame_lock=threading.Lock(), latest_frame=image,
            latest_color_frame=image, latest_timestamp=stamp,
            latest_rgb_metadata={"device_frame_number": 42, "device_timestamp_ms": 12.0,
                                 "device_timestamp_domain": "hardware_clock"})
        requested = {f"{name}.pos": 20 for name in collect.JOINTS}
        robot = SimpleNamespace(cameras={"wrist": cam(), "external": cam()},
            config=SimpleNamespace(num_read_retries=2),
            bus=SimpleNamespace(sync_read=lambda *a, **kw: {name: 0 for name in collect.JOINTS}),
            send_action=lambda action: {name: min(value, 5) for name, value in action.items()})
        sample = collect.capture_sample(robot, SimpleNamespace(get_action=lambda: requested))
        self.assertEqual(sample["sent"], [5]*6)
        self.assertEqual(sample["requested"], [20]*6)
        self.assertEqual(sample["state"], [0]*6)
        self.assertEqual(sample["cameras"]["external"]["device_frame_number"], 42)
        self.assertLessEqual(sample["times"]["state_read_end_ns"], sample["times"]["command_send_start_ns"])
        image[:] = 255
        self.assertEqual(int(sample["images"]["wrist"].sum()), 0)
        robot.cameras["wrist"].latest_timestamp = time.perf_counter() - 1
        with self.assertRaisesRegex(RuntimeError, "stale"):
            collect.capture_sample(robot, SimpleNamespace(get_action=lambda: requested))


class DatasetIntegrationTests(unittest.TestCase):
    def test_resume_appends_without_losing_first_episode(self):
        import sys
        sys.path.insert(0, str(collect.HERE / "lerobot" / "src"))
        import numpy as np
        import pyarrow.parquet as pq
        from lerobot.datasets import LeRobotDataset
        from lerobot.configs.video import VideoEncoderConfig
        cfg = collect.load_config(collect.HERE / "collection_config.json")
        cfg.update(fps=2, width=64, height=48, start_pose=None, start_pose_policy="manual",
                   camera_sizes={"wrist": [64, 36], "external": [64, 48]})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "resume_test"
            options = dict(root=root, image_writer_threads=2, streaming_encoding=False,
                rgb_encoder=VideoEncoderConfig(vcodec="h264", preset="fast", crf=18))
            dataset = LeRobotDataset.create("local/resume_test", 2, features=collect.make_features(cfg),
                robot_type="so101_follower", use_videos=True, **options)
            (root / "collection_config.json").write_text(json.dumps(cfg))
            (root / "start_pose.json").write_text(json.dumps({"pose": [0]*6}))
            (root / "timing").mkdir()
            notes = []
            for ep in range(2):
                if ep:
                    previous, reference = collect.resume_state(root, cfg)
                    self.assertEqual(len(previous), 1)
                    self.assertEqual(reference, [0]*6)
                    dataset = LeRobotDataset.resume("local/resume_test", **options)
                try:
                    for frame in range(2):
                        dataset.add_frame({"observation.state": np.full(6, ep, np.float32),
                            "action": np.full(6, ep, np.float32),
                            "action.requested": np.full(6, ep, np.float32),
                            "observation.images.wrist": np.full((36, 64, 3), 80+ep, np.uint8),
                            "observation.images.external": np.full((48, 64, 3), 120+ep, np.uint8),
                            "task": "offline resume test"})
                    dataset.save_episode(parallel_encoding=False)
                finally:
                    dataset.finalize()
                notes.append({"episode_index": ep, **cfg["episodes"][ep], "start_pose": [ep]*6})
                (root / "episode_notes.json").write_text(json.dumps(notes))
                (root / "timing" / f"episode_{ep:06d}.jsonl").write_text("{}\n")
            import pyarrow as pa
            table = pa.concat_tables([pq.read_table(p) for p in sorted((root / "data").rglob("*.parquet"))]).to_pydict()
            self.assertEqual(table["episode_index"], [0, 0, 1, 1])
            self.assertEqual(table["observation.state"], [[0.0]*6]*2 + [[1.0]*6]*2)
            info = json.loads((root / "meta/info.json").read_text())
            self.assertEqual(info["total_episodes"], 2)
            self.assertEqual(info["total_frames"], 4)

    def test_real_lerobot_writer_two_videos_and_timing_validator(self):
        self.dataset_roundtrip(sample=False)

    def test_sample_writer_and_validator(self):
        self.dataset_roundtrip(sample=True)

    def dataset_roundtrip(self, sample):
        import sys
        sys.path.insert(0, str(collect.HERE / "lerobot" / "src"))
        import numpy as np
        from lerobot.datasets import LeRobotDataset, VideoEncodingManager
        from lerobot.configs.video import VideoEncoderConfig
        from validate_dataset import validate

        cfg = collect.load_config(collect.HERE / "collection_config.json")
        cfg.update(width=64, height=48, fps=2)
        cfg["start_pose"] = [0]*6
        if sample:
            cfg.update(collection_mode="sample", collection_limit=1)
        cfg["camera_sizes"] = {"wrist": [64, 36], "external": [64, 48]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            dataset = LeRobotDataset.create("local/offline_test", 2, root=root,
                robot_type="so101_follower", features=collect.make_features(cfg),
                use_videos=True, image_writer_threads=2, streaming_encoding=False,
                rgb_encoder=VideoEncoderConfig(vcodec="h264", preset="fast", crf=18))
            (root / "timing").mkdir()
            (root / "collection_config.json").write_text(json.dumps(cfg))
            (root / "start_pose.json").write_text(json.dumps({"pose": [0]*6}))
            notes = []
            try:
                with VideoEncodingManager(dataset):
                    for ep, plan in enumerate(cfg["episodes"][:1] if sample else cfg["episodes"]):
                        rows = []
                        base = 10_000_000_000 + ep * 5_000_000_000
                        for frame in range(3):
                            t = base + frame * 500_000_000
                            times = {"host_unix_ns": 1_800_000_000_000_000_000 + t,
                                "state_read_start_ns": t, "state_read_end_ns": t + 1,
                                "command_send_start_ns": t + 3, "command_send_end_ns": t + 4}
                            cameras = {name: {"host_buffer_ready_ns": t - 5,
                                "device_timestamp_ms": frame * 500., "device_frame_number": frame,
                                "device_timestamp_domain": "hardware_clock"} for name in ("wrist", "external")}
                            dataset.add_frame({"observation.state": np.zeros(6, np.float32),
                                "action": np.full(6, 5, np.float32), "action.requested": np.full(6, 20, np.float32),
                                "observation.images.wrist": np.full((36, 64, 3), 80, np.uint8),
                                "observation.images.external": np.full((48, 64, 3), 120, np.uint8),
                                "task": "offline test"})
                            rows.append({"episode_index": ep, "frame_index": frame, "state": [0]*6,
                                "requested": [20]*6, "sent": [5]*6, "times": times, "cameras": cameras})
                        (root / "timing" / f"episode_{ep:06d}.jsonl").write_text(
                            "".join(json.dumps(row) + "\n" for row in rows))
                        dataset.save_episode(parallel_encoding=False)
                        notes.append({"episode_index": ep, **plan, "frames": 3, "success": True,
                                      "tail_confirmed": True, "settled_mark_ns": base})
            finally:
                dataset.finalize()
            (root / "episode_notes.json").write_text(json.dumps(notes))
            report = validate(root, sample=sample)
            expected_frames = 3 if sample else 24
            self.assertEqual(report["frames"], expected_frames)
            self.assertEqual(report["videos"]["wrist"]["decoded_frames"], expected_frames)
            if sample:
                with self.assertRaisesRegex(ValueError, "Expected 8"):
                    validate(root)
            path = root / "timing" / "episode_000000.jsonl"
            original = path.read_text()
            rows = [json.loads(line) for line in original.splitlines()]
            rows[0]["sent"] = [20]*6
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaisesRegex(ValueError, "action differs"):
                validate(root, decode_videos=False, sample=sample)


if __name__ == "__main__":
    unittest.main()
