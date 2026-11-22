"""Compare RGB visual RLPD at UTD 4 and 1 after a state-only pipeline finishes."""

import argparse
import csv
import fcntl
import json
import os
import subprocess
import sys
import time
from hashlib import file_digest
from pathlib import Path

from envs.so101_state.goal_policy import GoalJointPolicy
from scripts.train_pipeline import wait_for_teacher


def write_json(path, values):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, indent=2) + "\n")
    tmp.replace(path)


def timed_evals(directory):
    path = directory / "evaluation_time.csv"
    if not path.exists():
        return {}
    with path.open() as stream:
        return {
            int(row["step"]): {k: float(v) for k, v in row.items() if k != "step"}
            for row in csv.DictReader(stream)
            if row.get("lift_success_rate")
        }


def summarize(root, exit_codes):
    histories = {k: timed_evals(root / f"utd{k}") for k in (4, 1)}
    runs = {}
    for utd, history in histories.items():
        rows = [{"step": step, **result} for step, result in sorted(history.items())]
        runs[f"utd{utd}"] = {
            "exit_code": exit_codes[utd],
            "latest": rows[-1] if rows else None,
            "best": max(
                rows, key=lambda r: (r["success_rate"], r["lift_success_rate"]), default=None
            ),
            "first_90_percent": next((r for r in rows if r["success_rate"] >= 0.90), None),
        }
    common = sorted(histories[4].keys() & histories[1].keys())
    matched = [
        {
            "step": step,
            "utd4": histories[4][step],
            "utd1": histories[1][step],
            "utd1_speedup": histories[4][step]["elapsed_seconds"]
            / histories[1][step]["elapsed_seconds"],
        }
        for step in common
    ]
    write_json(root / "comparison.json", {"runs": runs, "matched_steps": matched})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--gpus",
        required=True,
        nargs="+",
        type=int,
        metavar="GPU",
        help="Matching GPU candidates in preference order. Idle cards are chosen first.",
    )
    args = parser.parse_args()
    src, out = args.pipeline.resolve(), args.output.resolve()
    config = json.loads((src / "pipeline_config.json").read_text())
    if len(set(args.gpus)) < 2 or len(set(args.gpus)) != len(args.gpus):
        parser.error("supply at least two distinct GPU indices")
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".launch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if any((out / f"utd{k}").exists() for k in (4, 1)):
        parser.error("this comparison has already launched a trainer")
    status = out / "status.json"
    children = {}
    try:
        write_json(status, {"phase": "waiting_for_state", "pid": os.getpid()})
        wait_for_teacher(src, config["state_steps"])
        teacher = src / "visual" / "teacher.pt"
        metadata = GoalJointPolicy.load(teacher).metadata
        best = json.loads((src / "state" / "best_evaluation.json").read_text())
        with (src / "state" / "best_checkpoint.pt").open("rb") as stream:
            if (metadata["training_step"], metadata["source_sha256"]) != (
                best["step"],
                file_digest(stream, "sha256").hexdigest(),
            ):
                raise ValueError("exported teacher does not match the completed state's best")
        demos = Path(config["rgb_demos"])
        report = json.loads((demos / "validation.json").read_text())
        if report != config["demo_validation"] or report["successful_placements"] != 100:
            raise ValueError("the 100 validated demonstrations have changed")
        common = [
            "--steps",
            str(config["visual_steps"]),
            "--num-envs",
            "8",
            "--device",
            "cuda",
            "--seed",
            str(config["seed"]),
            "--evaluation-episodes",
            "100",
            "--evaluation-interval",
            "10000",
            "--teacher-weight",
            "1.0",
            "--teacher-checkpoint",
            str(teacher),
            "--demos",
            str(demos),
            "--visual-dr",
            "--dynamics-dr",
            "--actuator-dr",
        ]
        gpu_info = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        gpu_rows = {
            int(row[0]): row[1:] for row in csv.reader(gpu_info.splitlines(), skipinitialspace=True)
        }
        if len({gpu_rows[i][1] for i in args.gpus}) != 1:
            raise ValueError("throughput comparison requires the same GPU model")
        compute = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
            text=True,
        )
        processes = [
            row for row in csv.reader(compute.splitlines(), skipinitialspace=True) if len(row) == 2
        ]
        occupied = {uuid for uuid, _ in processes}

        def load(index):
            uuid, _, free_mib = gpu_rows[index]
            return (1, -int(free_mib)) if uuid in occupied else (0, 0)

        indices = sorted(args.gpus, key=load)[:2]
        launches = {}
        for utd, index in zip((4, 1), indices, strict=True):
            uuid, model, free_mib = gpu_rows[index]
            run = out / f"utd{utd}"
            run.mkdir()
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "scripts.train_so101_vision_rlpd",
                *common,
                "--run-dir",
                str(run),
                "--utd-ratio",
                str(utd),
            ]
            env = {
                **os.environ,
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "CUDA_VISIBLE_DEVICES": uuid,
                "MUJOCO_GL": "egl",
                "MUJOCO_EGL_DEVICE_ID": str(index),
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            }
            with (run / "train.log").open("x") as log:
                children[utd] = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            launches[f"utd{utd}"] = {
                "pid": children[utd].pid,
                "gpu": index,
                "uuid": uuid,
                "model": model,
                "free_mib_at_launch": int(free_mib),
                "other_compute_pids_at_launch": [int(pid) for gpu, pid in processes if gpu == uuid],
                "command": cmd,
            }
        write_json(
            out / "launch.json",
            {
                "teacher": metadata,
                "demos_sha256": report["source_sha256"],
                "demos": report["episodes"],
                "eval_seed_start": config["seed"] + 1_000_000,
                "eval_episodes": 100,
                "source_dir": str(Path(__file__).resolve().parents[1]),
                "runs": launches,
            },
        )
        write_json(status, {"phase": "training", "pid": os.getpid()})
        while True:
            codes = {k: process.poll() for k, process in children.items()}
            summarize(out, codes)
            if all(code is not None for code in codes.values()):
                break
            time.sleep(30)
        write_json(
            status, {"phase": "failed" if any(codes.values()) else "complete", "exit_codes": codes}
        )
        if any(codes.values()):
            raise SystemExit(1)
    except Exception as error:
        write_json(
            status,
            {
                "phase": "failed",
                "error": str(error),
                "children": {k: p.pid for k, p in children.items()},
            },
        )
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
