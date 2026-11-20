"""Both arms HOME before each attempt; Enter releases leader and records teleop."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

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
    images, cameras = {}, {}
    for name in ("wrist", "external"):
        images[name], cameras[name] = snapshot(robot.cameras[name], name == "external")
    times["camera_snapshot_end_ns"] = time.perf_counter_ns()
    return {
        "state": [float(measured[name]) for name in JOINTS],
        "requested": vector(requested), "sent": vector(sent),
        "times": times, "cameras": cameras, "images": images,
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


def prepare_episode(robot, leader, cfg, root, index, attempt, *,
                    key_fn=read_key, home_fn=None, sample_fn=capture_sample, sleep_fn=time.sleep):
    """Home/hold both arms, then hand control over only on a fresh Enter."""
    if home_fn is None:
        from homing import home_pair
        home_fn = home_pair

    def discard_keys():
        # An Enter typed during the preceding save/homing must not start capture.
        while True:
            key = key_fn()
            if key == "q":
                raise RuntimeError("Episode preparation cancelled")
            if key is None:
                return

    discard_keys()
    folder = root / "homing"
    folder.mkdir(exist_ok=True)
    report_path = folder / f"episode_{index:06d}_attempt_{attempt:03d}.json"
    trial = dict(cfg, home_both_on_start=True)
    report = {"episode_index": index, "attempt": attempt, "host_start_unix_ns": time.time_ns()}
    print("PREP: both arms will home now. Keep hands and objects clear; q cancels.", flush=True)
    try:
        report["homing"] = home_fn(robot, leader, trial, cancelled=lambda: key_fn() == "q")
        report["host_home_reached_unix_ns"] = time.time_ns()
        report["result"] = "homed"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        discard_keys()
        print("BOTH ARMS HOLDING HOME. Arrange the printed cube/frame layout.", flush=True)
        print("Take hold of the LEADER handle, then press Enter: leader torque releases and recording starts.",
              flush=True)
        while True:
            key = key_fn()
            if key == "q":
                raise RuntimeError("Episode preparation cancelled")
            positions = {name: arm.bus.sync_read("Present_Position", num_retry=2)
                         for name, arm in (("follower", robot), ("leader", leader))}
            poses = [[float(p[n]) for n in JOINTS] for p in positions.values()]
            if not all(check_pose(p, cfg["start_pose"], cfg["start_joint_tolerance_deg"],
                                  cfg["start_gripper_tolerance"]) for p in poses):
                raise RuntimeError(f"An arm left HOME during preparation; recording not started: {positions}")
            if key in ("\r", "\n"):
                if not check_pose(poses[0], poses[1], cfg["start_joint_tolerance_deg"],
                                  cfg["start_gripper_tolerance"]):
                    raise RuntimeError("Arms no longer match at HOME; recording not started")
                break
            sleep_fn(0.05)
        leader.bus.disable_torque()
        report["host_leader_released_unix_ns"] = time.time_ns()
        staged = sample_fn(robot, leader)
        if not check_pose(staged["state"], cfg["start_pose"], cfg["start_joint_tolerance_deg"],
                          cfg["start_gripper_tolerance"]):
            raise RuntimeError("Follower left HOME before the first frame; recording not started")
        report["first_frame_pose"] = staged["state"]
        report["result"] = "handed_over"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return staged
    except BaseException as error:
        report.update(result="stopped", error=str(error) or type(error).__name__)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        raise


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
                                           fps=cfg["fps"], use_rgb=True, use_depth=False),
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
        print("Before EVERY attempt, both arms home automatically, then hold until Enter.")
        print("Saving/rejecting an attempt begins the next homing sequence; keep both paths clear.")
        episode_limit = cfg.get("collection_limit", len(cfg["episodes"]))
        with VideoEncodingManager(dataset):
            for index in range(len(notes), episode_limit):
                plan = cfg["episodes"][index]
                attempt = len(list((root / "homing").glob(f"episode_{index:06d}_attempt_*.json")))
                while True:
                    attempt += 1
                    print(f"Episode {index}: {plan}. Homing begins before scene preparation.", flush=True)
                    staged = prepare_episode(robot, leader, cfg, root, index, attempt)
                    pose = staged["state"]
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
                        frame = {"observation.state": np.array(sample["state"], np.float32),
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
                        if key == "q":
                            return
                        continue
                    if index + 1 == episode_limit:
                        print("Last episode: support the arm before confirming; torque releases after saving.", flush=True)
                    if input("Confirm successful placement and full tail? y to save, otherwise retry: ").strip().lower() != "y":
                        dataset.clear_episode_buffer()
                        continue
                    # Sidecar is staged first; a failure is detectable by the offline validator.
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
    if cfg.get("start_pose") is None:
        raise ValueError("Set a six-value start_pose for the homing recorder")
    if cfg.get("follower_wrist_offset_deg", 0) != 0:
        raise ValueError("Both-arm HOME recording requires software wrist offset 0")
    for value in (args.home_speed_deg_s, args.home_gripper_speed):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Homing speeds must be positive and finite")
    cfg.update(auto_home_on_start=False, home_both_on_start=False,
        home_before_each_attempt=True, wait_for_leader_after_home=False,
        scene_ready_gate=False, start_pose_policy="homed", resume=args.resume,
        home_speed_deg_s=args.home_speed_deg_s, home_gripper_speed_per_s=args.home_gripper_speed,
        collection_workflow="both_arms_home_each_attempt")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    if args.sample:
        cfg.update(collection_mode="sample", collection_limit=1, dataset_repo_id="local/so101_homed_sample")
        cfg["dataset_root"] = str(Path("datasets") / ("sample_homed_pair_" + stamp))
    else:
        cfg["dataset_root"] = str(Path("datasets") / ("homed_eight_" + stamp))
    if args.output is not None:
        cfg["dataset_root"] = str(args.output)
    if args.resume:
        root = Path(cfg["dataset_root"])
        root = root if root.is_absolute() else HERE / root
        previous = json.loads((root / "collection_config.json").read_text())
        if previous.get("collection_workflow") != cfg["collection_workflow"] or previous.get("start_pose") != cfg["start_pose"]:
            raise ValueError("Resume requires an existing both-arm homed dataset with the same HOME target")
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "collection_config.json")
    parser.add_argument("--record", action="store_true", help="Connect hardware, home both arms before each attempt, and record")
    parser.add_argument("--sample", action="store_true", help="One accepted sample instead of eight episodes")
    parser.add_argument("--output", type=Path, help="Fresh dataset folder; relative paths are under teleop")
    parser.add_argument("--resume", action="store_true", help="Continue this recorder's existing eight-episode dataset")
    parser.add_argument("--home-speed-deg-s", type=float, default=30.0)
    parser.add_argument("--home-gripper-speed", type=float, default=40.0)
    args = parser.parse_args()
    if args.resume and (args.output is None or args.sample):
        parser.error("--resume requires --output and cannot be combined with --sample")
    cfg = build_config(args)
    print("Both-arm HOME target:", dict(zip(JOINTS, cfg["start_pose"])))
    print(f"Homing speed: up to {cfg['home_speed_deg_s']:g} deg/s; gripper {cfg['home_gripper_speed_per_s']:g} points/s.")
    print("Each episode/attempt: home BOTH arms -> hold for scene prep -> Enter -> release leader and record.")
    if not args.record:
        print("Offline preview only; no devices connected.")
        print(json.dumps(cfg, indent=2))
        return
    record(cfg)


if __name__ == "__main__":
    main()
