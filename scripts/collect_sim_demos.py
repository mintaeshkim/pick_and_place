"""Collect verified scripted SO-101 pick-and-place demonstrations."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from itertools import chain
from pathlib import Path

from envs.so101_state.config import TaskConfig
from envs.so101_state.demos import DemoDataset, ScriptedDemonstrator
from envs.so101_state.env import SO101_TASK, SO101GoalEnv
from envs.so101_state.simulation import DEFAULT_SCENE, FRAME_OUTER_HALF_M

FRAME_SIDES = ("base", "far", "+y", "-y")


def coverage_targets(episodes):
    per_side, remainder = divmod(episodes, len(FRAME_SIDES))
    targets = {}
    for i, side in enumerate(FRAME_SIDES):
        bins = 2 if side in ("base", "far") else 4
        per_bin, rest = divmod(per_side + int(i < remainder), bins)
        for index in range(bins):
            targets[side, index] = per_bin + int(index < rest)
    return targets


def coverage_bin(task, cube_xy, frame_xy, clearance):
    dx, dy = cube_xy - frame_xy
    if abs(dy) <= FRAME_OUTER_HALF_M:
        return ("base" if dx < 0 else "far"), int(dy >= 0)
    x_mid = (task.cube_xy_low_m[0] + task.cube_xy_high_m[0]) / 2
    half_y = task.cube_xy_high_m[1] if dy > 0 else -task.cube_xy_low_m[1]
    frame_y = task.goal_xyz_low_m[1] if dy > 0 else task.goal_xyz_high_m[1]
    # Split the lateral band between its exclusion boundary and furthest possible reset.
    outer = abs(dy) >= (clearance + half_y + abs(frame_y)) / 2
    return ("+y" if dy > 0 else "-y"), 2 * int(cube_xy[0] >= x_mid) + int(outer)


def collect_balanced(env, args, demonstrator):
    targets = coverage_targets(args.episodes)
    clearance = FRAME_OUTER_HALF_M + env.world.model.geom_size[env.world.cube_geom, 1]
    retries = {
        "base": (
            "base_pitch_80",
            ScriptedDemonstrator(
                env, ik_control=replace(env.control_config, preferred_gripper_pitch_deg=80.0)
            ),
        ),
        "far": (
            "far_reach",
            # Reach over the far wall, then return to the nominal pitch for placement.
            ScriptedDemonstrator(
                env,
                ik_control=replace(env.control_config, preferred_gripper_pitch_deg=100.0),
                transport_control=env.control_config,
                descend_tolerance_m=0.005,
                transit_height_m=0.076,
            ),
        ),
    }
    episodes, rows = [], []
    accepted = Counter()
    reference_seeds = (
        [int(ep.metadata["seed"]) for ep in DemoDataset.load(args.reference).episodes]
        if args.reference
        else []
    )
    seen = set()
    for seed in chain(reference_seeds, range(args.seed, args.seed + args.max_attempts)):
        if seed in seen:
            continue
        if len(seen) >= args.max_attempts:
            break
        seen.add(seed)
        _, info = env.reset(seed=seed)
        cube, frame = info["cube_position_true_m"], info["goal_xyz_m"]
        region = coverage_bin(env.task, cube[:2], frame[:2], clearance)
        if accepted[region] >= targets[region]:
            continue
        side, index = region
        episode = demonstrator.collect(seed)
        default_failure = demonstrator.failure_reason if episode is None else ""
        method, retry_failure = "default", ""
        if episode is None and side in retries:
            method, retry = retries[side]
            episode = retry.collect(seed)
            retry_failure = retry.failure_reason if episode is None else ""
        rows.append(
            {
                "seed": seed,
                "cube_xyz_m": cube.tolist(),
                "frame_xyz_m": frame.tolist(),
                "cube_yaw_deg": info["cube_yaw_deg"],
                "frame_yaw_deg": info["frame_yaw_deg"],
                "side": side,
                "bin": index,
                "saved": episode is not None,
                "method": method,
                "default_failure": default_failure,
                "retry_failure": retry_failure,
            }
        )
        if episode is None:
            continue
        episode.metadata.update(
            scene=DEFAULT_SCENE,
            collection_side=side,
            collection_bin=index,
            collection_method=method,
        )
        accepted[region] += 1
        episodes.append(episode)
        if len(episodes) % 10 == 0 or len(episodes) == args.episodes:
            print(
                f"collected {len(episodes)}/{args.episodes} seed={seed} "
                f"steps={len(episode.actions)} method={method}",
                flush=True,
            )
        if len(episodes) == args.episodes:
            break
    if len(episodes) != args.episodes:
        missing = {
            key: target - accepted[key] for key, target in targets.items() if target > accepted[key]
        }
        raise RuntimeError(f"collected {len(episodes)}/{args.episodes}; remaining bins {missing}")
    summary = {
        "scene": DEFAULT_SCENE,
        "episodes": len(episodes),
        "table_goals": len(episodes),
        "air_goals": 0,
        "mean_episode_steps": sum(len(ep.actions) for ep in episodes) / len(episodes),
        "mean_final_error_m": sum(ep.metadata["final_error_m"] for ep in episodes) / len(episodes),
        "failed_attempts": dict(
            Counter(
                row["retry_failure"] or row["default_failure"] for row in rows if not row["saved"]
            )
        ),
        "saved_by_side": {
            side: sum(accepted[key] for key in targets if key[0] == side) for side in FRAME_SIDES
        },
        "saved_by_method": dict(Counter(row["method"] for row in rows if row["saved"])),
    }
    return (
        episodes,
        summary,
        {
            **summary,
            "first_seed": args.seed,
            "last_seed_seen": seed,
            "candidates_seen": len(seen),
            "reference_seeds_retained": sum(
                ep.metadata["seed"] in reference_seeds for ep in episodes
            ),
            "attempts": rows,
            "bins": [
                {"side": side, "bin": index, "target": target, "saved": accepted[side, index]}
                for (side, index), target in targets.items()
            ],
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=("frame", "point"), default="frame")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-attempts", type=int, default=1000)
    parser.add_argument(
        "--reference", type=Path, help="Try these demo seeds first in balanced collection"
    )
    parser.add_argument(
        "--balanced",
        action="store_true",
        help="Fill successful demo quotas on all four frame sides",
    )
    args = parser.parse_args()
    if args.episodes < 1 or args.max_attempts < 1:
        parser.error("--episodes and --max-attempts must be positive")
    if args.balanced and args.task != "frame":
        parser.error("--balanced requires the frame task")
    if args.reference and not args.balanced:
        parser.error("--reference requires --balanced")

    report_path = args.output.with_suffix(".collection.json")
    if args.balanced and (args.output.exists() or report_path.exists()):
        parser.error("balanced dataset and collection report must have new paths")

    env = SO101GoalEnv(
        task=TaskConfig() if args.task == "point" else SO101_TASK,
    )
    demonstrator = ScriptedDemonstrator(env)
    if args.balanced:
        with env:
            episodes, summary, report = collect_balanced(env, args, demonstrator)
        DemoDataset(tuple(episodes)).save(args.output)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
        print(f"Saved {args.output}")
        return
    episodes = []
    point_targets = {True: args.episodes // 2, False: args.episodes - args.episodes // 2}
    goal_counts = {True: 0, False: 0}
    failures: dict[str, int] = {}
    try:
        for attempt in range(args.max_attempts):
            episode = demonstrator.collect(args.seed + attempt)
            if episode is None:
                reason = demonstrator.failure_reason
                failures[reason] = failures.get(reason, 0) + 1
                continue
            metadata = episode.metadata
            metadata["scene"] = DEFAULT_SCENE
            table_goal = metadata["table_goal"]
            if args.task == "point" and goal_counts[table_goal] >= point_targets[table_goal]:
                continue
            episodes.append(episode)
            goal_counts[table_goal] += 1
            print(
                f"collected {len(episodes)}/{args.episodes} "
                f"seed={metadata['seed']} steps={len(episode.actions)} "
                f"error={metadata['final_error_m']:.4f}"
            )
            if len(episodes) == args.episodes:
                break
    finally:
        env.close()

    if len(episodes) != args.episodes:
        raise RuntimeError(f"collected only {len(episodes)} successful demos")
    dataset = DemoDataset(tuple(episodes))
    dataset.save(args.output)
    summary = {
        "scene": DEFAULT_SCENE,
        "episodes": len(episodes),
        "table_goals": goal_counts[True],
        "air_goals": goal_counts[False],
        "mean_episode_steps": sum(len(episode.actions) for episode in episodes) / len(episodes),
        "mean_final_error_m": sum(episode.metadata["final_error_m"] for episode in episodes)
        / len(episodes),
        "failed_attempts": failures,
    }
    print(json.dumps(summary, indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
