"""Evaluate the RGB policy on 100 fixed simulation seeds or compare two training runs."""

import argparse
import csv
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np
import torch

from config import DEFAULT_POLICY, TaskConfig
from rl.loop import evaluate_goal_env
from rl.policy import GoalNormalizer, VisionJointPolicy
from task.env import VisualFrameEnv
from task.observations import CAMERAS
from task.world import saved_camera_geometry

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--checkpoint",
        type=Path,
        help="evaluate a training checkpoint instead of the pretrained RGB policy",
    )
    source.add_argument("--policy", type=Path, help="evaluate a different RGB policy file")
    source.add_argument(
        "--compare",
        type=Path,
        nargs=2,
        metavar=("RUN_A", "RUN_B"),
        help="compare logged evaluations at matching steps; no new rollouts",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="new results directory (default for the pretrained policy: runs/eval)",
    )
    parser.add_argument(
        "--record-seeds",
        type=int,
        nargs="+",
        metavar="SEED",
        help="save wrist and external videos for these evaluation seeds",
    )
    args = parser.parse_args(argv)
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

    weights = (args.policy or args.checkpoint or DEFAULT_POLICY).resolve()
    if not weights.is_file():
        parser.error(f"weights not found: {weights}")
    default_output = (
        weights.parent / "eval" if args.policy or args.checkpoint else ROOT / "runs/eval"
    )
    output = args.output.resolve() if args.output else default_output
    if output.exists():
        parser.error(f"{output} already exists; choose a new --output directory")
    seeds = args.record_seeds or []
    if any(seed not in range(1_000_000, 1_000_100) for seed in seeds):
        parser.error("recorded seeds must be between 1000000 and 1000099")
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    load = VisionJointPolicy.from_checkpoint if args.checkpoint else VisionJointPolicy.load
    policy = load(weights, device)
    print(json.dumps(evaluate_policy(policy, output, 100, 1_000_000, seeds), indent=2))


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
    task = TaskConfig(**settings["task_config"])
    settings["task_config"] = asdict(task)
    settings["camera_geometry"] = saved_camera_geometry(settings["camera_geometry"])
    dr = settings.get("domain_randomization", {})
    if dr.get("latency_dr"):
        raise ValueError("This evaluator supports fixed command delays, not randomized delays.")
    env = VisualFrameEnv(
        task=task,
        external_camera_height_m=settings["camera_geometry"]["external"]["height_m"],
        control=policy.control,
        visual_dr=dr.get("visual_dr") or False,
        external_depth=policy.external_depth,
        **{key: bool(dr.get(key)) for key in ("dynamics_dr", "actuator_dr")},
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
    path = run / "evaluation_time.csv"
    if not path.exists():
        path = run / "evaluation.csv"
    if not path.exists():
        return {}
    with path.open() as stream:
        return {
            int(row["step"]): {
                "step": int(row["step"]),
                "placement": float(row["success_rate"]),
                "lift": float(row["lift_success_rate"]),
                "elapsed_seconds": float(row["elapsed_seconds"])
                if "elapsed_seconds" in row
                else None,
                "transitions_per_second": float(row["transitions_per_second"])
                if "transitions_per_second" in row
                else None,
            }
            for row in csv.DictReader(stream)
            if row.get("lift_success_rate")
        }


def summarize(rows: dict) -> dict:
    ordered = [rows[k] for k in sorted(rows)]
    return {
        "latest": ordered[-1] if ordered else None,
        "best": max(ordered, key=lambda row: (row["placement"], row["lift"]), default=None),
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
    if full_curve:
        report["matched_curve"] = [
            {"step": s, "reference": previous[s], "candidate": current[s]} for s in common
        ]
    return report


if __name__ == "__main__":
    main()
