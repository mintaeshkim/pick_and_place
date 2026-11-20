"""RGBD teleop recorder: two RGB videos plus lossless native/aligned external depth."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

from rgbd_capture import DEPTH_INDEX, DepthWriter, create_rgbd_camera, snapshot_rgbd

HERE = Path(__file__).resolve().parent
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
DIRECTIONS = ("between_arm_and_frame", "beyond_frame", "left", "right")


def load_config(path, hardware=False):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    counts = Counter(row["direction"] for row in cfg["episodes"])
    if counts != Counter({name: 2 for name in DIRECTIONS}):
        raise ValueError("Plan must contain exactly two successful episodes per direction")
    if len({row["frame_layout"] for row in cfg["episodes"]}) < 2:
        raise ValueError("Plan must include multiple frame layouts")
    if cfg["settle_tail_s"] < 1 or cfg["max_episode_s"] <= cfg["settle_tail_s"]:
        raise ValueError("Tail must be >=1 second and shorter than episode timeout")
    for name in ("fps", "width", "height", "start_joint_tolerance_deg", "start_gripper_tolerance"):
        if not isinstance(cfg[name], (int, float)) or cfg[name] <= 0:
            raise ValueError(f"{name} must be positive")
    limit = cfg.get("max_relative_target")
    if limit is not None and (not isinstance(limit, (int, float)) or not math.isfinite(limit) or limit <= 0):
        raise ValueError("max_relative_target must be null or positive and finite")
    if not math.isfinite(cfg.get("follower_wrist_offset_deg", 0)):
        raise ValueError("follower_wrist_offset_deg must be finite")
    for name in ("wrist", "external"):
        size = camera_size(cfg, name)
        if len(size) != 2 or any(type(value) is not int or value <= 0 or value % 2 for value in size):
            raise ValueError(f"{name} camera size must be two positive even integers")
    if cfg.get("start_pose") is not None:
        pose = cfg["start_pose"]
        if len(pose) != 6 or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in pose):
            raise ValueError("start_pose must contain six finite joint/gripper values")
        if not 0 <= pose[5] <= 100:
            raise ValueError("start_pose gripper must be in 0-100")
    if cfg.get("auto_home_on_start", False):
        if not cfg.get("home_pose_verified", False) or cfg.get("start_pose") is None:
            raise ValueError("Automatic homing requires a physically verified start_pose")
        for name in ("home_speed_deg_s", "home_gripper_speed_per_s", "home_tracking_error_deg"):
            if not math.isfinite(cfg[name]) or cfg[name] <= 0:
                raise ValueError(f"{name} must be positive")
    if hardware:
        for name in ("follower_port", "leader_port", "follower_id", "leader_id", "external_serial"):
            if not cfg[name] or str(cfg[name]).startswith("SET_"):
                raise ValueError(f"Fill in {name} before --record")
        if not isinstance(cfg["wrist_index"], int) or cfg["wrist_index"] < 0:
            raise ValueError("Fill in wrist_index before --record")
        if cfg["leader_port"].lower() == cfg["follower_port"].lower():
            raise ValueError("Leader and follower must have different ports")
    return cfg


def camera_size(cfg, name):
    """Width/height override per stream, with legacy shared-size fallback."""
    return tuple(cfg.get("camera_sizes", {}).get(name, [cfg["width"], cfg["height"]]))


def vector(action):
    return [float(action[f"{name}.pos"]) for name in JOINTS]


def map_leader_action(action, wrist_offset_deg=0):
    """Apply a physical wrist alignment correction, independently of HOME."""
    mapped = dict(action)
    mapped["wrist_roll.pos"] = float(mapped["wrist_roll.pos"]) + wrist_offset_deg
    if not all(math.isfinite(mapped[n + ".pos"]) for n in JOINTS):
        raise ValueError("Non-finite teleop target")
    if not -180 <= mapped["wrist_roll.pos"] <= 180:
        raise ValueError("Corrected wrist target outside [-180, 180]; reposition leader wrist")
    return mapped


def check_pose(measured, reference, joint_tol, gripper_tol):
    return all(abs(a - b) <= (gripper_tol if i == 5 else joint_tol)
               for i, (a, b) in enumerate(zip(measured, reference, strict=True)))


def snapshot(camera, external=False):
    """Copy the buffered RGB image and its metadata together, never a later frame's time."""
    with camera.frame_lock:
        frame = camera.latest_color_frame if external else camera.latest_frame
        stamp = camera.latest_timestamp
        metadata = dict(getattr(camera, "latest_rgb_metadata", {})) if external else {}
        if frame is None or stamp is None:
            raise RuntimeError("Camera has not produced a frame")
        frame = frame.copy()
    age = time.perf_counter() - stamp
    if age < 0 or age > 0.5:
        raise RuntimeError(f"Camera frame stale or invalid: {age:.3f}s")
    metadata["host_buffer_ready_ns"] = round(stamp * 1_000_000_000)
    return frame, metadata


def capture_sample(robot, leader):
    """Measure state, snapshot cameras, then send and log the final returned target."""
    times = {"host_unix_ns": time.time_ns(), "state_read_start_ns": time.perf_counter_ns()}
    measured = robot.bus.sync_read("Present_Position", num_retry=robot.config.num_read_retries)
    times["state_read_end_ns"] = time.perf_counter_ns()
    requested = map_leader_action(leader.get_action(), getattr(robot, "wrist_offset_deg", 0))
    times["command_send_start_ns"] = time.perf_counter_ns()
    sent = robot.send_action(dict(requested))
    times["command_send_end_ns"] = time.perf_counter_ns()
    wrist, wrist_meta = snapshot(robot.cameras["wrist"])
    bundle = snapshot_rgbd(robot.cameras["external"])
    images = {"wrist": wrist, "external": bundle["rgb"]}
    cameras = {"wrist": wrist_meta, "external": bundle["rgb_metadata"],
               "external_depth": bundle["depth_metadata"]}
    times["camera_snapshot_end_ns"] = time.perf_counter_ns()
    return {
        "state": [float(measured[name]) for name in JOINTS],
        "requested": vector(requested), "sent": vector(sent),
        "times": times, "cameras": cameras, "images": images,
        "depth_arrays": {"raw": bundle["raw"], "aligned": bundle["aligned"]},
        "depth": {"device_frame_number": bundle["depth_metadata"]["device_frame_number"],
                  "paired_color_frame_number": bundle["rgb_metadata"]["device_frame_number"]},
    }


def read_key():
    import msvcrt
    if msvcrt.kbhit():
        key = msvcrt.getwch().lower()
        if key in ("\x00", "\xe0"):
            msvcrt.getwch()
            return None
        return key
    return None


def make_features(cfg):
    features = {
        name: {"dtype": "float32", "shape": (6,), "names": list(JOINTS)}
        for name in ("observation.state", "action", "action.requested")
    }
    for name in ("wrist", "external"):
        width, height = camera_size(cfg, name)
        features[f"observation.images.{name}"] = {
            "dtype": "video", "shape": (height, width, 3),
            "names": ["height", "width", "channels"],
        }
    features[DEPTH_INDEX] = {"dtype": "int64", "shape": (1,), "names": ["depth_frame_index"]}
    return features


def resume_state(root, cfg):
    """Check local completed episodes before opening hardware or appending data."""
    info = json.loads((root / "meta/info.json").read_text())
    old_cfg = json.loads((root / "collection_config.json").read_text())
    notes = json.loads((root / "episode_notes.json").read_text())
    if info["total_episodes"] != len(notes) or [n["episode_index"] for n in notes] != list(range(len(notes))):
        raise ValueError("Saved metadata and episode notes disagree; cannot safely resume")
    if info["fps"] != cfg["fps"] or old_cfg["episodes"] != cfg["episodes"]:
        raise ValueError("Cannot resume with different FPS or episode plan")
    for name, expected in make_features(cfg).items():
        actual = info["features"].get(name, {})
        if actual.get("dtype") != expected["dtype"] or actual.get("shape") != list(expected["shape"]):
            raise ValueError(f"Resume feature mismatch: {name}")
    if old_cfg.get("follower_wrist_offset_deg", 0) != cfg.get("follower_wrist_offset_deg", 0):
        raise ValueError("Cannot change wrist mapping while resuming")
    for note, plan in zip(notes, cfg["episodes"]):
        if any(note[k] != plan[k] for k in ("direction", "frame_layout")):
            raise ValueError("Saved episode labels disagree with plan")
    expected_files = {f"episode_{i:06d}.jsonl" for i in range(len(notes))}
    if {p.name for p in (root / "timing").glob("*.jsonl")} != expected_files:
        raise ValueError("Timing files include missing or unfinished episodes; inspect before resuming")
    reference = json.loads((root / "start_pose.json").read_text())["pose"]
    return notes, reference


def configure_follower_hold(robot):
    """Configure position control with a measured hold target before torque-on."""
    from lerobot.motors.feetech.feetech import OperatingMode
    from homing import hold_current_position
    robot.bus.disable_torque()
    robot.bus.configure_motors()
    for motor in robot.bus.motors:
        robot.bus.write("Operating_Mode", motor, OperatingMode.POSITION.value)
        robot.bus.write("P_Coefficient", motor, robot.config.position_p_coefficient)
        robot.bus.write("I_Coefficient", motor, robot.config.position_i_coefficient)
        robot.bus.write("D_Coefficient", motor, robot.config.position_d_coefficient)
        if motor == "gripper":
            robot.bus.write("Max_Torque_Limit", motor, 500)
            robot.bus.write("Protection_Current", motor, 250)
            robot.bus.write("Overload_Torque", motor, 25)
    hold_current_position(robot.bus)


def record(cfg):
    # Imports intentionally deferred: plan validation never loads hardware drivers.
    sys.path.insert(0, str(HERE / "lerobot" / "src"))
    import numpy as np
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig
    from lerobot.datasets import LeRobotDataset, VideoEncodingManager
    from lerobot.configs.video import VideoEncoderConfig
    from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
    from lerobot.robots.so_follower.so_follower import SO101Follower
    from lerobot.teleoperators.so_leader.config_so_leader import SO101LeaderConfig
    from lerobot.teleoperators.so_leader.so_leader import SO101Leader
    from homing import hold_current_position, home, home_pair, release_leader_for_recording

    class HoldingFollower(SO101Follower):
        def __init__(self, config):
            super().__init__(config)
            self.cameras["external"] = create_rgbd_camera(config.cameras["external"],
                (cfg["external_depth"]["native_width"], cfg["external_depth"]["native_height"]))

        def configure(self):
            # Configure while torque stays off, then seed the target with measured
            # position. The vendor torque_disabled context would enable torque
            # before a stale Goal_Position register was replaced.
            configure_follower_hold(self)

    root = Path(cfg["dataset_root"])
    root = root if root.is_absolute() else HERE / root
    resuming = cfg.get("resume", False)
    if root.exists() and not resuming:
        raise FileExistsError(f"Use a fresh dataset_root; will not overwrite {root}")
    resume_notes, resume_reference = resume_state(root, cfg) if resuming else ([], None)
    if len(resume_notes) >= cfg.get("collection_limit", len(cfg["episodes"])):
        print("All requested episodes are already saved.")
        return
    print("Dataset folder:", root, flush=True)
    wrist_width, wrist_height = camera_size(cfg, "wrist")
    external_width, external_height = camera_size(cfg, "external")
    cameras = {
        "wrist": OpenCVCameraConfig(index_or_path=cfg["wrist_index"], width=wrist_width,
                                     height=wrist_height, fps=cfg["fps"], fourcc="MJPG",
                                     backend=cfg.get("wrist_backend", 0)),
        "external": RealSenseCameraConfig(serial_number_or_name=cfg["external_serial"],
                                           width=external_width, height=external_height,
                                           fps=cfg["fps"], use_rgb=True, use_depth=True),
    }
    robot = HoldingFollower(SO101FollowerConfig(port=cfg["follower_port"], id=cfg["follower_id"],
        cameras=cameras, use_degrees=True, max_relative_target=cfg["max_relative_target"],
        perturb_enabled=False))
    leader = SO101Leader(SO101LeaderConfig(port=cfg["leader_port"], id=cfg["leader_id"], use_degrees=True))
    robot.wrist_offset_deg = cfg.get("follower_wrist_offset_deg", 0)
    # A recording session must never launch interactive calibration unexpectedly.
    if not robot.calibration or not leader.calibration:
        raise ValueError("Existing leader and follower calibration files are required")
    features = make_features(cfg)
    dataset = None
    depth_writer = None
    notes = resume_notes
    startup_home_report = None
    try:
        if not cfg.get("auto_home_on_start", False) and not cfg.get("home_both_on_start", False):
            print("Manual start: no automatic homing. Follower will hold its current pose; leader stays torque-off.",
                  flush=True)
        leader.connect(calibrate=False)
        robot.connect(calibrate=False)
        if not robot.is_calibrated or not leader.is_calibrated:
            raise ValueError("Selected calibration must match both arms before teleoperation")
        if cfg.get("auto_home_on_start", False):
            print("Startup homing ACTIVE; q cancels. This is not collision-aware.")
            startup_home_report = {"target": list(cfg["start_pose"]),
                "host_start_unix_ns": time.time_ns(),
                "initial": robot.bus.sync_read("Present_Position", num_retry=2)}
            home(robot, cfg["start_pose"], cfg, cancelled=lambda: read_key() == "q")
            startup_home_report.update(host_end_unix_ns=time.time_ns(),
                final=robot.bus.sync_read("Present_Position", num_retry=2), result="reached")
        for name, camera in robot.cameras.items():
            if (camera.width, camera.height) != camera_size(cfg, name):
                raise ValueError("Actual camera resolution differs from configured resolution")
        calibration = dict(robot.cameras["external"].camera_calibration)
        if resuming:
            previous = json.loads((root / "camera_calibration.json").read_text())
            for field in ("serial_number", "fps", "depth_scale_m_per_unit", "color_intrinsics",
                          "native_depth_intrinsics", "depth_to_color_extrinsics", "aligned_depth_intrinsics"):
                if previous[field] != calibration[field]:
                    raise ValueError(f"Cannot resume after camera calibration/profile changed: {field}")
        writer_options = dict(root=root, image_writer_threads=4, streaming_encoding=False,
                              rgb_encoder=VideoEncoderConfig(vcodec="h264", preset="fast", crf=18))
        if resuming:
            dataset = LeRobotDataset.resume(cfg["dataset_repo_id"], **writer_options)
            (root / ("collection_config_before_resume_" + str(time.time_ns()) + ".json")).write_text(
                (root / "collection_config.json").read_text(), encoding="utf-8")
            print(f"Resuming with {len(notes)} accepted episodes; next episode is {len(notes)}.")
        else:
            dataset = LeRobotDataset.create(cfg["dataset_repo_id"], cfg["fps"],
                robot_type="so101_follower", features=features, use_videos=True, **writer_options)
        (root / "collection_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        (root / "camera_calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
        depth_writer = DepthWriter(root)
        if startup_home_report is not None:
            (root / "startup_homing.json").write_text(json.dumps(startup_home_report, indent=2), encoding="utf-8")
        timing_dir = root / "timing"
        timing_dir.mkdir(exist_ok=resuming)
        reference = resume_reference if resuming else cfg.get("start_pose")
        if reference is not None and not resuming:
            (root / "start_pose.json").write_text(json.dumps({"names": JOINTS,
                "pose": reference, "source": "configured_target",
                "units": "five joints in degrees; gripper 0-100"}), encoding="utf-8")
            print("Configured starting-pose target:", dict(zip(JOINTS, reference)))
        print("Use the leader to restore the starting pose between episodes; no between-episode homing.")
        episode_limit = cfg.get("collection_limit", len(cfg["episodes"]))
        automatic_start_done = False
        handoff_pending = cfg.get("wait_for_leader_after_home", False)
        with VideoEncodingManager(dataset):
            for index in range(len(notes), episode_limit):
                plan = cfg["episodes"][index]
                while True:
                    print(f"Episode {index}: {plan}. Place cube/frame and restore the starting arm pose.")
                    automatic_start = cfg.get("home_both_on_start", False) and not automatic_start_done
                    if automatic_start:
                        try:
                            report = home_pair(robot, leader, cfg, cancelled=lambda: read_key() == "q")
                        except Exception as error:
                            (root / "startup_homing_error.json").write_text(
                                json.dumps({"error": str(error), "target": cfg["start_pose"],
                                            "host_unix_ns": time.time_ns()}, indent=2), encoding="utf-8")
                            raise
                        (root / "startup_homing.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                        release_leader_for_recording(leader, cancelled=lambda: read_key() == "q")
                        staged = capture_sample(robot, leader)
                        pose = staged["state"]
                        if not check_pose(pose, reference, cfg["start_joint_tolerance_deg"],
                                          cfg["start_gripper_tolerance"]):
                            raise RuntimeError("Follower moved outside HOME tolerance before first recording frame")
                        automatic_start_done = True
                    else:
                        if handoff_pending:
                            from collect_after_home import wait_for_leader
                            wait_for_leader(robot, leader, reference, cfg,
                                            cancelled=lambda: read_key() == "q")
                            handoff_pending = False
                        print("Staging teleop starts immediately: FOLLOWER WILL MOVE toward the leader's current pose.",
                              flush=True)
                        if cfg.get("start_pose_policy") == "manual":
                            print("Manually restore the starting pose. No numerical HOME requirement is enforced.")
                        elif reference is None:
                            print("Recording starts immediately; current follower pose becomes the episode start reference.")
                        else:
                            print("Recording starts automatically when both arms reach the configured start pose; q stops/releases torque.")
                    scene_ready = not cfg.get("scene_ready_gate", False)
                    if not scene_ready:
                        print("Prepare the printed cube direction/frame layout. Press Enter when ready; staging teleop stays live.",
                              flush=True)
                    last_start_report = -math.inf
                    while not automatic_start:
                        tick = time.perf_counter()
                        key = read_key()
                        if key == "q":
                            return
                        if key in ("\r", "\n"):
                            scene_ready = True
                        staged = capture_sample(robot, leader)
                        pose = staged["state"]
                        if scene_ready and (cfg.get("start_pose_policy") == "manual" or reference is None or all(check_pose(candidate, reference,
                                cfg["start_joint_tolerance_deg"], cfg["start_gripper_tolerance"])
                                for candidate in (pose, staged["requested"]))):
                            break
                        if scene_ready and reference is not None and cfg.get("start_pose_policy") != "manual" and tick - last_start_report >= 1:
                            differences = {}
                            for i, name in enumerate(JOINTS):
                                tolerance = cfg["start_gripper_tolerance"] if i == 5 else cfg["start_joint_tolerance_deg"]
                                if any(abs(candidate[i] - reference[i]) > tolerance
                                       for candidate in (pose, staged["requested"])):
                                    differences[name] = {"target": round(reference[i], 1),
                                        "follower": round(pose[i], 1), "leader": round(staged["requested"][i], 1)}
                            print("Scene ready; waiting for episode-0 starting pose. Outside tolerance:",
                                  differences, flush=True)
                            last_start_report = tick
                        time.sleep(max(0, 1 / cfg["fps"] - (time.perf_counter() - tick)))
                    if reference is None:
                        reference = pose
                        (root / "start_pose.json").write_text(json.dumps({"names": JOINTS,
                            "pose": reference, "units": "five joints in degrees; gripper 0-100"}), encoding="utf-8")
                    rows, finish_ns, rejected = [], None, False
                    start = time.perf_counter()
                    print("Teleop ACTIVE: f = cube released and settled (records 1s more); r = reject; q = stop/release torque.")
                    while True:
                        tick = time.perf_counter()
                        key = read_key()
                        if key in ("r", "q"):
                            rejected = True
                            break
                        if key == "f" and finish_ns is None:
                            finish_ns = time.perf_counter_ns()
                        # First saved observation is exactly the one accepted by the start-pose gate.
                        sample = staged if not rows else capture_sample(robot, leader)
                        depth_writer.enqueue(index, len(rows), sample.pop("depth_arrays"), sample["depth"])
                        frame = {"observation.state": np.array(sample["state"], np.float32),
                            DEPTH_INDEX: np.array([len(rows)], np.int64),
                            "action": np.array(sample["sent"], np.float32),
                            "action.requested": np.array(sample["requested"], np.float32),
                            "task": "Pick up the red cube and place it inside the green frame"}
                        frame.update({f"observation.images.{name}": image for name, image in sample.pop("images").items()})
                        dataset.add_frame(frame)
                        rows.append({"episode_index": index, "frame_index": len(rows), **sample})
                        if finish_ns is not None and sample["times"]["state_read_start_ns"] - finish_ns >= cfg["settle_tail_s"] * 1e9:
                            break
                        if time.perf_counter() - start >= cfg["max_episode_s"]:
                            print("Timeout: attempt rejected, not counted as success.")
                            rejected = True
                            break
                        time.sleep(max(0, 1 / cfg["fps"] - (time.perf_counter() - tick)))
                    if rejected:
                        dataset.clear_episode_buffer()
                        depth_writer.discard_episode(index)
                        if key == "q":
                            return
                        continue
                    if index + 1 == episode_limit:
                        print("Last episode: support the arm before confirming; torque releases after saving.", flush=True)
                    if input("Confirm successful placement and full tail? y to save, otherwise retry: ").strip().lower() != "y":
                        dataset.clear_episode_buffer()
                        depth_writer.discard_episode(index)
                        continue
                    # Sidecar is staged first; a failure is detectable by the offline validator.
                    depth_writer.flush()
                    path = timing_dir / f"episode_{index:06d}.jsonl"
                    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                    dataset.save_episode(parallel_encoding=False)
                    notes.append({"episode_index": index, **plan, "success": True,
                        "start_pose": pose, "settled_mark_ns": finish_ns, "frames": len(rows),
                        "success_source": "operator", "tail_confirmed": True})
                    (root / "episode_notes.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
                    print(f"Saved episode {index}; accepted {len(notes)}/{episode_limit}")
                    break
    finally:
        try:
            try:
                if depth_writer is not None:
                    depth_writer.close()
            finally:
                if dataset is not None:
                    dataset.finalize()
        finally:
            try:
                if robot.bus.is_connected:
                    # A camera can fail before robot.is_connected becomes true.
                    # Close the motor bus directly rather than calling the robot
                    # disconnect decorator, which rejects partial connections.
                    robot.bus.disconnect(disable_torque=robot.config.disable_torque_on_disconnect)
            finally:
                for camera in robot.cameras.values():
                    if camera.is_connected:
                        camera.disconnect()
                if leader.is_connected:
                    leader.disconnect()


def build_config(args):
    cfg = load_config(args.config, hardware=args.record)
    if any(v <= 0 for v in (args.depth_width, args.depth_height)):
        raise ValueError("Depth dimensions must be positive")
    if args.fps is not None:
        if args.fps <= 0:
            raise ValueError("FPS must be positive")
        cfg["fps"] = args.fps
    cfg.update(start_pose=None, auto_home_on_start=False, home_both_on_start=False,
        wait_for_leader_after_home=False, start_pose_policy="manual", scene_ready_gate=True,
        collection_workflow="rgbd_manual", resume=args.resume,
        dataset_repo_id="local/so101_rgbd_eight",
        external_depth={"enabled":True,"native_width":args.depth_width,"native_height":args.depth_height,
            "format":"Z16","storage":"lossless_uint16_png","aligned_to":"external_rgb","require_usb3":True})
    prefix = "rgbd_eight_"
    if args.sample:
        cfg.update(collection_mode="sample", collection_limit=1, dataset_repo_id="local/so101_rgbd_sample")
        prefix = "sample_rgbd_"
    cfg["dataset_root"] = str(Path("datasets") / (prefix + time.strftime("%Y%m%d_%H%M%S")))
    if args.output is not None:
        cfg["dataset_root"] = str(args.output)
    if args.resume:
        root = Path(cfg["dataset_root"])
        root = root if root.is_absolute() else HERE / root
        old = json.loads((root / "collection_config.json").read_text())
        if old.get("collection_workflow") != "rgbd_manual" or old.get("external_depth") != cfg["external_depth"]:
            raise ValueError("Resume requires an existing RGBD dataset with the same depth settings")
        notes = json.loads((root / "episode_notes.json").read_text())
        expected = sum(n["frames"] for n in notes)
        for kind in ("raw","aligned"):
            if len(list((root / "depth" / ("external_"+kind)).rglob("*.png"))) != expected:
                raise ValueError("Depth files do not match saved episodes; inspect before resuming")
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "collection_config.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--record", action="store_true", help="Connect arms/cameras and record RGBD teleop")
    mode.add_argument("--check-cameras", action="store_true", help="Camera-only RGBD test; no arm connection")
    parser.add_argument("--sample", action="store_true", help="One accepted episode instead of eight")
    parser.add_argument("--use-current-pose", action="store_true", help="Compatibility flag; manual starts are already the default")
    parser.add_argument("--output", type=Path, help="Fresh dataset folder (relative paths under teleop), or camera-check output")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--depth-width", type=int, default=640)
    parser.add_argument("--depth-height", type=int, default=480)
    parser.add_argument("--fps", type=int, help="Recording/RGB/depth frame rate; default from collection config")
    args = parser.parse_args()
    if args.resume and (args.output is None or args.sample or args.check_cameras):
        parser.error("--resume requires --output and cannot be combined with --sample or --check-cameras")
    cfg = build_config(args)
    if args.check_cameras:
        from check_depth_cameras import check_cameras
        output = args.output or Path("runs") / ("rgbd_camera_check_" + time.strftime("%Y%m%d_%H%M%S"))
        check_cameras(cfg, output)
    elif args.record:
        record(cfg)
    else:
        print("Offline RGBD plan only; no devices connected. Enter starts each recording, including samples.")
        print(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    main()
