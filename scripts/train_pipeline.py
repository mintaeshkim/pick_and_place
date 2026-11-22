"""Train a state teacher, then a visual actor, with DR enabled from the first step."""

import argparse
import csv
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import file_digest
from pathlib import Path

from agent.rlpd import DEFAULT_UTD_RATIO
from envs.so101_state.demos import DemoDataset
from envs.so101_state.goal_policy import GoalJointPolicy
from envs.so101_state.randomization import ACTUATOR_DR_RANGES, DYNAMICS_DR_RANGES
from envs.so101_vision.demos import load_demos
from envs.so101_vision.env import SO101VisionEnv
from envs.so101_vision.randomization import VISUAL_DR_RANGES


def wait_for_teacher(directory: Path, steps: int) -> None:
    """Wait for an existing state-only pipeline to finish training and exporting."""
    config = json.loads((directory / "state/run_config.json").read_text())
    if config["steps"] != steps:
        raise ValueError("state step count must match the existing pipeline")
    print(f"Waiting for the state teacher in {directory}", flush=True)
    while True:
        status = json.loads((directory / "pipeline_status.json").read_text())
        if status["state"] == "failed":
            raise RuntimeError(f"state pipeline failed: {status}")
        if status["phase"] == "teacher_ready" and status["state"] == "waiting_for_visual":
            break
        launch = directory / "launch.json"
        if launch.exists():
            pid = json.loads(launch.read_text())["pid"]
            alive = True
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                alive = False
            process = Path(f"/proc/{pid}/stat")
            if process.exists() and process.read_text().split(") ", 1)[1].startswith("Z"):
                alive = False
            if not alive:
                if json.loads((directory / "pipeline_status.json").read_text()) != status:
                    continue  # The producer may have published teacher_ready just before exiting.
                raise RuntimeError("state pipeline exited without exporting a teacher")
        time.sleep(5)
    with (directory / "state/evaluation.csv").open() as source:
        last_step = max(int(row["step"]) for row in csv.DictReader(source))
    if last_step < steps:
        raise ValueError("state training must finish before visual training starts")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demos", type=Path, required=True)
    parser.add_argument("--rgb-demos", type=Path, required=True)
    parser.add_argument(
        "--external-depth",
        action="store_true",
        help="Use the shared RGB-D demos for a depth-enabled visual actor",
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--state-steps", type=int, default=500_000)
    parser.add_argument("--visual-steps", type=int, default=1_000_000)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--utd-ratio", type=int, default=DEFAULT_UTD_RATIO)
    parser.add_argument("--evaluation-episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--state-only",
        action="store_true",
        help="Train and export the state teacher, then wait for visual training",
    )
    mode.add_argument(
        "--continue-visual",
        action="store_true",
        help="Wait for an existing state-only pipeline, then train a fresh visual actor",
    )
    args = parser.parse_args()
    if (
        min(
            args.state_steps,
            args.visual_steps,
            args.num_envs,
            args.utd_ratio,
            args.evaluation_episodes,
        )
        < 1
    ):
        parser.error("steps, environment count, UTD, and evaluation count must be positive")
    args.run_dir = args.run_dir.resolve()
    args.rgb_demos = args.rgb_demos.resolve()
    state_dir, visual_dir = args.run_dir / "state", args.run_dir / "visual"
    demonstrations = args.run_dir / "demos.npz"
    lock = None
    if args.continue_visual:
        if not (state_dir / "run_config.json").is_file() or not visual_dir.is_dir():
            parser.error("--continue-visual requires an existing state-only pipeline")
        lock = (args.run_dir / ".visual-continuation.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (visual_dir / "run_config.json").exists():
            parser.error("visual training already exists; use its trainer's --resume instead")
    else:
        args.run_dir.mkdir(parents=True, exist_ok=False)
        state_dir.mkdir()
        visual_dir.mkdir()
        shutil.copy2(args.demos, demonstrations)

    def status(phase, state, **extra):
        content = (
            json.dumps(
                {"phase": phase, "state": state, "utc": datetime.now(UTC).isoformat(), **extra},
                indent=2,
            )
            + "\n"
        )
        filename = "visual_schedule_status.json" if args.continue_visual else "pipeline_status.json"
        paths = [args.run_dir / filename]
        if args.continue_visual and phase in ("visual_training", "complete"):
            paths.append(args.run_dir / "pipeline_status.json")
        for path in paths:
            temporary = path.with_suffix(".tmp")
            temporary.write_text(content)
            temporary.replace(path)

    def run(module, directory, options):
        command = [sys.executable, "-u", "-m", f"scripts.{module}", *map(str, options)]
        print(f"Running {module}: {' '.join(command)}", flush=True)
        with (directory / f"{module}.log").open("x") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)

    phase = "demo_validation"
    try:
        status(phase, "running")
        dataset = DemoDataset.load(demonstrations)
        if any(episode.metadata["source"] != "sim" for episode in dataset.episodes):
            raise ValueError("this pipeline currently uses verified simulation demonstrations")
        with SO101VisionEnv(
            control=dataset.control_config,
            visual_dr=True,
            dynamics_dr=True,
            actuator_dr=True,
            external_depth=args.external_depth,
        ) as env:
            _, report = load_demos(args.rgb_demos, env)
            with demonstrations.open("rb") as source:
                if file_digest(source, "sha256").hexdigest() != report["source_sha256"]:
                    raise ValueError("RGB demonstrations must come from the same state dataset")
            if report["visual_dr"] != VISUAL_DR_RANGES:
                raise ValueError("RGB demonstrations must use the current visual DR ranges")
            if env.world.command_delay_steps != [1] * 6:
                raise ValueError("the final pipeline requires the common 40 ms command delay")
            configuration = {
                **{
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()
                },
                "initialization": "from_scratch",
                "demonstrations": len(dataset.episodes),
                "render_config": env.render_config,
                "task_config": asdict(env.task),
                "control_config": asdict(env.control_config),
                "state_dr": {"dynamics": DYNAMICS_DR_RANGES, "actuator": ACTUATOR_DR_RANGES},
                "visual_dr": {
                    "vision": VISUAL_DR_RANGES,
                    "dynamics": DYNAMICS_DR_RANGES,
                    "actuator": ACTUATOR_DR_RANGES,
                },
                "teacher_weight": 1.0,
                "demo_validation": report,
            }
        filename = "visual_schedule_config.json" if args.continue_visual else "pipeline_config.json"
        (args.run_dir / filename).write_text(json.dumps(configuration, indent=2) + "\n")
        common = [
            "--num-envs",
            args.num_envs,
            "--utd-ratio",
            args.utd_ratio,
            "--seed",
            args.seed,
            "--device",
            args.device,
            "--evaluation-episodes",
            args.evaluation_episodes,
            "--dynamics-dr",
            "--actuator-dr",
        ]
        teacher = visual_dir / "teacher.pt"
        if args.continue_visual:
            phase = "waiting_for_state"
            status(phase, "waiting")
            wait_for_teacher(args.run_dir, args.state_steps)
        else:
            phase = "state_training"
            status(phase, "running")
            run(
                "train_so101_rlpd",
                state_dir,
                [
                    "--demos",
                    demonstrations,
                    "--run-dir",
                    state_dir,
                    "--steps",
                    args.state_steps,
                    *common,
                ],
            )
            phase = "teacher_export"
            status(phase, "running")
            run(
                "export_goal_policy",
                visual_dir,
                [
                    "--checkpoint",
                    state_dir / "best_checkpoint.pt",
                    "--output",
                    teacher,
                ],
            )
        best = json.loads((state_dir / "best_evaluation.json").read_text())
        metadata = GoalJointPolicy.load(teacher).metadata
        if metadata["training_step"] != best["step"]:
            raise ValueError("exported teacher must be the new state run's best checkpoint")
        with (state_dir / "best_checkpoint.pt").open("rb") as source:
            if metadata["source_sha256"] != file_digest(source, "sha256").hexdigest():
                raise ValueError("teacher must come from this state run's best checkpoint")
        if args.state_only:
            status("teacher_ready", "waiting_for_visual", teacher_best=best)
            return
        if json.loads((args.rgb_demos / "validation.json").read_text()) != report:
            raise ValueError("RGB demonstrations changed during state training")
        phase = "visual_training"
        status(phase, "running", teacher_best=best)
        run(
            "train_so101_vision_rlpd",
            visual_dir,
            [
                "--demos",
                args.rgb_demos,
                "--run-dir",
                visual_dir,
                "--steps",
                args.visual_steps,
                "--visual-dr",
                *(["--external-depth"] if args.external_depth else []),
                "--teacher-checkpoint",
                teacher,
                "--teacher-weight",
                1.0,
                *common,
            ],
        )
        status("complete", "complete", teacher_best=best)
    except BaseException as error:
        status(phase, "failed", error=str(error))
        raise
    finally:
        if lock is not None:
            lock.close()


if __name__ == "__main__":
    main()
