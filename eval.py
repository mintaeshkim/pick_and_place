"""Evaluate a visual policy on the 100 fixed seeds, or compare two existing training logs."""

import argparse
import csv
import hashlib
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np
import torch

from config import CONTROLLED_PLACEMENT, SYSID_XML, TaskConfig
from rl.loop import evaluate_goal_env
from rl.policy import GoalNormalizer, VisionJointPolicy
from task.env import VisualFrameEnv
from task.observations import CAMERAS
from task.world import ORIGINAL_APPEARANCE, saved_camera_geometry

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--checkpoint",
        type=Path,
        help="visual checkpoint (default: runs/final/rgb/best_checkpoint.pt)",
    )
    source.add_argument("--policy", type=Path, help="evaluate an exported visual actor instead")
    source.add_argument(
        "--compare",
        type=Path,
        nargs=2,
        metavar=("RUN_A", "RUN_B"),
        help="compare logged evaluations at matching steps; no new rollouts",
    )
    parser.add_argument(
        "--output", type=Path, help="new evaluation directory (default: eval/ next to the weights)"
    )
    parser.add_argument(
        "--record-seeds",
        type=int,
        nargs="+",
        metavar="SEED",
        help="save wrist and external videos for these evaluation seeds",
    )
    parser.add_argument(
        "--gripper-speed-ab",
        type=Path,
        metavar="CANDIDATE",
        help="paired simulation A/B with a validated empty-gripper speed fit",
    )
    args = parser.parse_args(argv)
    if args.gripper_speed_ab and (not args.policy or not args.output or args.record_seeds):
        parser.error("--gripper-speed-ab requires --policy and a new --output; no video recording")
    if args.compare:
        if args.record_seeds:
            parser.error("--record-seeds requires a policy or checkpoint")
        if args.output:
            report = compare(*args.compare, full_curve=True)
            args.output.mkdir(parents=True, exist_ok=False)
            (args.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
            report.pop("matched_curve")
        else:
            report = compare(*args.compare)
        print(json.dumps(report, indent=2))
        return

    weights = (
        args.policy or args.checkpoint or ROOT / "runs/final/rgb/best_checkpoint.pt"
    ).resolve()
    if not weights.is_file():
        parser.error(f"weights not found: {weights}")
    output = args.output.resolve() if args.output else weights.parent / "eval"
    if output.exists():
        parser.error(f"{output} already exists; choose a new --output directory")
    seeds = args.record_seeds or []
    if any(seed not in range(1_000_000, 1_000_100) for seed in seeds):
        parser.error("recorded seeds must be between 1000000 and 1000099")
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    load = VisionJointPolicy.load if args.policy else VisionJointPolicy.from_checkpoint
    policy = load(weights, device)
    if args.gripper_speed_ab:
        from robot.gripper_speed import load_candidate

        profile = load_candidate(args.gripper_speed_ab)
        print(f"Held-out speed fit: {profile['status']} (this is simulation only).", flush=True)
        report = evaluate_speed_ab(policy, output, profile)
        print(json.dumps(report["metrics"], indent=2))
        print(f"Paired results: {output / 'comparison.json'}")
        return
    print(json.dumps(evaluate_policy(policy, output, 100, 1_000_000, seeds), indent=2))


def _reset_signature(env):
    """Check the paired starts and sampled DR parameters, not GPU-rendered pixel bytes."""
    w = env.world
    m = w.model
    signature = hashlib.sha256()
    for value in (
        w.data.qpos,
        env.goal_xyz,
        m.body_quat[w.frame_body],
        m.body_mass,
        m.body_inertia,
        m.geom_friction,
        m.actuator_gainprm,
        m.actuator_biasprm,
        m.cam_pos,
        m.cam_quat,
        m.cam_fovy,
    ):
        signature.update(np.asarray(value).tobytes())
    if env.randomization:
        for value in [
            env.randomization.rgb_gain,
            *(light for light, _ in env.randomization.lights),
        ]:
            signature.update(value.tobytes())
    return signature.hexdigest()


def evaluate_speed_ab(policy, output, profile, *, seeds=range(1_000_000, 1_000_100)):
    delays = (*policy.control.joint_command_latency_s, policy.control.gripper_command_latency_s)
    if (
        policy.metadata["training_step"] != 650_000
        or policy.metadata["task_config"]["robot_xml"] != SYSID_XML
        or not np.allclose(delays, 0.04)
        or policy.control.fps != 25
    ):
        raise ValueError("use the frozen 650k SysID policy with its original 40 ms delays")
    output.mkdir(parents=True, exist_ok=False)
    results, metrics = {}, {}
    rates = (profile["opening_units_s"], profile["closing_units_s"])
    with (output / "episodes.jsonl").open("x", buffering=1) as log:
        for name in ("A_original", "B_speed_only"):
            trials = {}
            print(f"{name}: evaluating {len(seeds)} paired seeds", flush=True)
            with make_eval_env(policy) as env:
                if name == "B_speed_only":
                    env.world.gripper_step_limits = env.world.gripper_increments(rates)
                for seed in seeds:
                    obs, _ = env.reset(seed=seed)
                    start = _reset_signature(env)
                    if results and start != results["A_original"][seed]["start"]:
                        raise RuntimeError(
                            f"unmatched reset or DR at seed {seed}; refusing comparison"
                        )
                    while True:
                        action = policy.action_observation(obs["actor"])
                        obs, _, done, timeout, info = env.step(action)
                        if done or timeout:
                            break
                    trials[seed] = {
                        "start": start,
                        "lift": bool(info["picked"]),
                        "placement": bool(info["is_success"]),
                        "steps": env.steps,
                    }
                    log.write(json.dumps({"arm": name, "seed": seed, **trials[seed]}) + "\n")
            results[name] = trials
            metrics[name] = {
                k: sum(t[k] for t in trials.values()) / len(trials) for k in ("lift", "placement")
            }
    metrics["delta_pp_B_minus_A"] = {
        k: round(100 * (metrics["B_speed_only"][k] - metrics["A_original"][k]), 3)
        for k in ("lift", "placement")
    }
    metrics["paired_counts"] = {}
    for outcome in ("lift", "placement"):
        a, b = ({seed for seed, row in arm.items() if row[outcome]} for arm in results.values())
        metrics["paired_counts"][outcome] = {
            "both": len(a & b),
            "A_only": len(a - b),
            "B_only": len(b - a),
            "neither": len(seeds) - len(a | b),
        }
    report = {
        "training_step": 650_000,
        "source_sha256": policy.metadata["source_sha256"],
        "control_hz": policy.control.fps,
        "command_delay_ms": [round(delay * 1000) for delay in delays],
        "domain_randomization": policy.metadata.get("domain_randomization", {}),
        "render_config": policy.metadata.get("render_config"),
        "seeds": list(seeds),
        "candidate": profile,
        "metrics": metrics,
    }
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def evaluate_policy(policy, output: Path, episodes=100, seed=1_000_000, record_seeds=()):
    if episodes < 1 or not set(record_seeds).issubset(range(seed, seed + episodes)):
        raise ValueError("record seeds must belong to the evaluation seed range")
    output.mkdir(parents=True)
    with make_eval_env(policy) as env:
        recorder = _Recorder(env, output, record_seeds)
        try:
            metrics = evaluate_goal_env(
                recorder, _Actor(policy), GoalNormalizer(env.goal_spec), episodes, seed
            )
        finally:
            recorder.finish_clip()
        report = {
            "training_step": policy.metadata["training_step"],
            "seed": seed,
            "render_config": env.render_config,
            "camera_geometry": env.camera_geometry,
            "external_depth": policy.metadata.get("external_depth"),
            "visual_dr": env.randomization.ranges if env.randomization else None,
            "source_sha256": policy.metadata["source_sha256"],
            "metrics": metrics,
        }
        (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def make_eval_env(policy):
    settings = dict(policy.metadata)
    task = TaskConfig.from_saved(settings["task_config"])
    settings["task_config"] = json.loads(json.dumps(asdict(task)))
    settings["camera_geometry"] = saved_camera_geometry(settings["camera_geometry"])
    dr = settings.get("domain_randomization", {})
    if dr.get("latency_dr"):
        raise ValueError("latency DR evaluation belongs to the retired experiment code")
    env = VisualFrameEnv(
        task=task,
        external_camera_height_m=settings["camera_geometry"]["external"]["height_m"],
        appearance=settings["render_config"].get("appearance", ORIGINAL_APPEARANCE),
        control=policy.control,
        visual_dr=dr.get("visual_dr") or False,
        external_depth=policy.external_depth,
        goal_mask=getattr(policy, "goal_mask", False),
        dynamics_dr=bool(dr.get("dynamics_dr")),
        actuator_dr=dr.get("actuator_dr") or False,
        # Early controlled actors were exported before they carried the timeout setting.
        timeout_terminal=task.placement_rule == CONTROLLED_PLACEMENT
        and settings.get("placement_protocol", {}).get("timeout_terminal", True),
    )
    try:
        for key, actual in (
            ("render_config", env.render_config),
            ("camera_geometry", env.camera_geometry),
            ("goal_spec", asdict(env.goal_spec)),
            ("task_config", asdict(env.task)),
        ):
            if json.loads(json.dumps(actual)) != settings[key]:
                raise ValueError(f"evaluation {key} differs from the checkpoint")
    except BaseException:
        env.close()
        raise
    return env


class _Actor:
    def __init__(self, policy):
        self.policy = policy

    def act(self, proprio, deterministic=False, **images):
        if not deterministic:
            raise ValueError("evaluation must use deterministic actions")
        return self.policy.action_observation({"proprio": proprio, **images})


class _Video:
    def __init__(self, path, size, fps):
        width, height = size
        self.process = subprocess.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-n",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, rgb):
        self.process.stdin.write(rgb.tobytes())

    def close(self):
        self.process.stdin.close()
        if self.process.wait() != 0:
            raise RuntimeError("evaluation video encoding failed")


class _Recorder(gym.Wrapper):
    def __init__(self, env, output, seeds):
        super().__init__(env)
        self.output, self.seeds = output, set(seeds)
        self.directory = None
        self.writers = {}
        self.trace = []

    def reset(self, *, seed=None, options=None):
        self.finish_clip()
        observation, info = self.env.reset(seed=seed, options=options)
        if seed in self.seeds:
            self.directory = self.output / f"episode_{seed}"
            self.directory.mkdir()
            self.trace = []
            self.capture(observation, info)
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        if self.directory is not None:
            self.capture(observation, info, action)
        if terminated or truncated:
            self.finish_clip()
        return observation, reward, terminated, truncated, info

    def capture(self, observation, info, action=None):
        # Reuse the frames that produced this actor observation; do not render again.
        views = {}
        for index, view in enumerate(CAMERAS):
            rgb = self.env.rgb_frames[view]
            if self.env.randomization is not None:
                gain = self.env.randomization.rgb_gain[index, :, 0, 0]
                rgb = np.clip(np.rint(rgb * gain), 0, 255).astype(np.uint8)
            views[view] = rgb
        external, wrist = views["external"], views["wrist"]
        height, width = max(external.shape[0], wrist.shape[0]), external.shape[1] + wrist.shape[1]
        paired = np.zeros((height + 64, width, 3), np.uint8)
        paired[64 : 64 + external.shape[0], : external.shape[1]] = external
        paired[64 : 64 + wrist.shape[0], external.shape[1] :] = wrist
        label = f"step {self.env.steps} | picked={info.get('picked', False)} | success={info['is_success']}"
        if "task_phase" in info:
            label += f" | {info['task_phase']}"
        cv2.putText(
            paired,
            "EXTERNAL                            WRIST",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
        )
        cv2.putText(paired, label, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        for name, rgb in {**views, "wrist_external": paired}.items():
            if name not in self.writers:
                self.writers[name] = _Video(
                    self.directory / f"{name}.mp4",
                    tuple(reversed(rgb.shape[:2])),
                    self.env.task.fps,
                )
            self.writers[name].write(rgb)
        command = (
            np.r_[info["joint_target_deg"], info["gripper_target"]]
            if action is not None
            else self.env.encoder.command_history[0]
        )
        self.trace.append(
            {
                "step": self.env.steps,
                "q": self.env.world.joint_state().tolist(),
                "qdot": self.env.world.joint_velocity().tolist(),
                "command": command.tolist(),
                "action": None if action is None else np.asarray(action).tolist(),
                "cube": observation["achieved_goal"].tolist(),
                "cube_speed": self.env.world.cube_speed,
                **{
                    key: info[key]
                    for key in (
                        "task_phase",
                        "aligned_at",
                        "grasped_at",
                        "lifted_at",
                        "carried_at",
                        "last_retry",
                    )
                    if key in info
                },
                **{
                    key: bool(info.get(key, False))
                    for key in (
                        "picked",
                        "is_success",
                        "cube_inside_frame",
                        "cube_on_table",
                        "cube_gripper_contact",
                    )
                },
            }
        )

    def finish_clip(self):
        if self.directory is None:
            return
        try:
            for writer in self.writers.values():
                writer.close()
            (self.directory / "trace.json").write_text(json.dumps(self.trace, indent=2) + "\n")
        finally:
            self.writers = {}
            self.directory = None


def read_evaluations(run: Path) -> dict:
    # Timing and ordered-stage metrics are recorded separately for the same rollouts.
    rows = {}
    metrics = {
        "success_rate": "placement",
        "lift_success_rate": "lift",
        "alignment_rate": "alignment",
        "grasp_rate": "grasp",
        "carry_rate": "carry",
        "elapsed_seconds": "elapsed_seconds",
        "transitions_per_second": "transitions_per_second",
    }
    for filename in ("evaluation_time.csv", "evaluation.csv"):
        path = run / filename
        if not path.is_file():
            continue
        with path.open() as stream:
            for row in csv.DictReader(stream):
                if not row.get("lift_success_rate") or not row.get("success_rate"):
                    continue
                step = int(row["step"])
                record = rows.setdefault(
                    step, {"step": step, "elapsed_seconds": None, "transitions_per_second": None}
                )
                record.update({k: float(row[col]) for col, k in metrics.items() if row.get(col)})
    return rows


def summarize(rows: dict) -> dict:
    ordered = [rows[k] for k in sorted(rows)]
    return {
        "latest": ordered[-1] if ordered else None,
        "best": max(
            ordered,
            key=lambda r: (
                r["placement"],
                r["lift"],
                r["step"] if r["placement"] == r["lift"] == 1 else 0,
            ),
            default=None,
        ),
        "first_90": next((row for row in ordered if row["placement"] >= 0.90), None),
        "first_100": next((row for row in ordered if row["placement"] == 1.0), None),
    }


def compare(reference: Path, candidate: Path, *, full_curve=False) -> dict:
    configs = [
        json.loads((run / "run_config.json").read_text())["training_config"]
        for run in (reference, candidate)
    ]
    for key in ("seed", "evaluation_interval", "evaluation_episodes"):
        if configs[0][key] != configs[1][key]:
            raise ValueError(f"evaluation settings differ: {key}")
    previous, current = read_evaluations(reference), read_evaluations(candidate)
    common = sorted(previous.keys() & current.keys())
    step = common[-1] if common else None
    report = {
        "reference": {"run": str(reference), **summarize(previous)},
        "candidate": {"run": str(candidate), **summarize(current)},
        "latest_matched": {"reference": previous[step], "candidate": current[step]}
        if step is not None
        else None,
    }
    best = report["reference"]["best"]
    if best and current:

        def delta(row):
            return {
                k: round(100 * (row[k] - best[k]), 6)
                for k in ("alignment", "grasp", "lift", "carry", "placement")
                if k in row and k in best
            }

        report["vs_reference_best"] = {
            "reference_step": best["step"],
            "candidate_at_reference_step": current.get(best["step"]),
            "candidate_latest_delta_pp": delta(report["candidate"]["latest"]),
            "candidate_best_delta_pp": delta(report["candidate"]["best"]),
        }
    if full_curve:
        report["matched_curve"] = [
            {"step": s, "reference": previous[s], "candidate": current[s]} for s in common
        ]
    return report


if __name__ == "__main__":
    main()
