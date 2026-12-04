"""Keep certified 0 mm actions; collect fresh linked IK demos at 5 and 10 mm."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from config import CONTROLLED_PLACEMENT, TABLE_HEIGHTS_MM
from demos.collect import ScriptedDemonstrator, collect_balanced, coverage_bin, retreat_rise_mm
from demos.dataset import DemoDataset, DemoError, DemoSource, _replay_episode
from demos.grasp_quality import measure_grasp, reject_grasp
from task.env import FrameEnv
from task.world import FRAME_OUTER_HALF_M


def height_quotas():
    """Ten examples per XY bin, with its extra example rotated across the three heights."""
    bins = [(side, b) for side, n in (("+y", 4), ("-y", 4), ("base", 2)) for b in range(n)]
    return {
        h: {key: 3 + int(i % 3 == level) for i, key in enumerate(bins)}
        for level, h in enumerate(TABLE_HEIGHTS_MM)
    }


def collect_heights(source_path: Path, output: Path):
    if output.exists():
        raise FileExistsError(output)
    source = DemoSource.load(source_path, for_training=True)
    previous = json.loads(source_path.with_name("placement-audit.json").read_text())
    task, control = source.dataset.task_config, source.dataset.control_config
    if not (
        control.link_wrist_to_pan
        and task.home_wrist_roll_deg == -90
        and task.exclude_far_starts
        and task.placement_rule == CONTROLLED_PLACEMENT
        and task.table_heights_mm == (0,)
        and previous["dataset_sha256"] == source.sha256
        and previous["new_passed"] == 100
    ):
        raise DemoError("expected the certified, nominal horizontal-linked dataset")
    task = replace(task, table_heights_mm=TABLE_HEIGHTS_MM)
    quotas = height_quotas()
    old = source.dataset.episodes
    episodes, counts, failed = [], Counter(), Counter()
    for ep in old:
        m = ep.metadata
        key = (m["collection_side"], m["collection_bin"])
        if counts[key] < quotas[0][key]:
            episodes.append(
                replace(
                    ep,
                    metadata={
                        **m,
                        "table_heights_mm": TABLE_HEIGHTS_MM,
                        "table_height_mm": 0,
                        "height_source": "retained",
                    },
                )
            )
            counts[key] += 1
    if counts != Counter(quotas[0]):
        raise DemoError("not enough archived 0 mm demos in each XY bin")
    print(f"Retaining the original trajectories for {len(episodes)} nominal demos.", flush=True)

    with FrameEnv(task=task, control=control, demo_stages=True) as env:
        expert = ScriptedDemonstrator(env)
        for i, h in enumerate(TABLE_HEIGHTS_MM[1:]):
            used = {ep.metadata["seed"] for ep in episodes}
            preferred = [ep.metadata["seed"] for ep in old if ep.metadata["seed"] not in used]
            print(f"Fresh IK collection at {h} mm", flush=True)
            batch, misses = collect_balanced(
                env,
                expert,
                count=sum(quotas[h].values()),
                targets=quotas[h],
                preferred=preferred,
                seed_start=100_000 + 25_000 * i,
                table_height_mm=h,
                horizontal_grasp=True,
            )
            for ep in batch:
                ep.metadata["height_source"] = "fresh_ik"
            episodes.extend(batch)
            failed.update(misses)

    publish_height_demos(output, episodes, failed, source.sha256)


def publish_height_demos(output, episodes, failed, source_sha=None):
    """Read the published format back and re-run every physical event before accepting it."""
    if output.exists():
        raise FileExistsError(output)
    quotas = height_quotas()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "verified"
        path = stage / "demos.npz"
        DemoDataset(tuple(episodes)).save(path)
        loaded = DemoSource.load(path, for_training=True)
        # Independently replay the serialized five-action episodes, including height, contact,
        # release, landing, passive confirmation and the original 0 mm states/rewards.
        rows, coverage = [], Counter()
        task, control = loaded.dataset.task_config, loaded.dataset.control_config
        with FrameEnv(
            task=task, control=control, demo_stages=True, **loaded.dataset.replay_physics
        ) as env:
            for ep in loaded.dataset.episodes:
                replay = _replay_episode(env, ep)
                m, progress = replay.metadata, env.progress
                h, seed = m["table_height_mm"], m["seed"]
                side, b = coverage_bin(
                    task,
                    ep.achieved_goals[0, :2],
                    ep.desired_goal[:2],
                    FRAME_OUTER_HALF_M + env.world.model.geom_size[env.world.cube_geom, 0],
                )
                quality = measure_grasp(env, ep)
                if (
                    reject_grasp(quality)
                    or retreat_rise_mm(replay) <= 0
                    or (side, b) != (m["collection_side"], m["collection_bin"])
                    or not np.isclose(env.world.table_z, h / 1000)
                    or not (
                        0
                        < progress.aligned_at
                        < m["close_at"]
                        <= progress.grasped_at
                        <= m["close_end"]
                        < progress.lifted_at
                        <= progress.carried_at
                    )
                    or any(
                        not np.array_equal(getattr(replay, key), getattr(ep, key))
                        for key in (
                            "actions",
                            "observations",
                            "desired_goal",
                            "achieved_goals",
                            "rewards",
                            "terminated",
                        )
                    )
                ):
                    raise DemoError(
                        f"height/ordered grasp/replay audit failed at {h} mm, seed {seed}"
                    )
                coverage[h, side, b] += 1
                rows.append(
                    dict(
                        seed=seed,
                        side=side,
                        table_height_mm=h,
                        height_source=m["height_source"],
                        reason="pass",
                        last_action_step=len(ep.actions),
                        lift_step=m["lift_tick"] // env.world.substeps,
                        release_tick=m["release_tick"],
                        landing_tick=m["landing_tick"],
                        confirm_tick=m["confirm_tick"],
                        release_height_mm=1000 * m["release_height_m"],
                        xy_landing_mm=1000 * m["landing_xy_distance_m"],
                        **quality,
                    )
                )
        if (
            coverage != {(h, *key): n for h, q in quotas.items() for key, n in q.items()}
            or len({r["seed"] for r in rows}) != 100
        ):
            raise DemoError("height-by-side coverage or unique seed count mismatch")
        by_height = {
            h: dict(Counter(r["side"] for r in rows if r["table_height_mm"] == h))
            for h in TABLE_HEIGHTS_MM
        }
        audit = {
            "dataset_sha256": loaded.sha256,
            "source_sha256": source_sha,
            "replay_physics": loaded.dataset.replay_physics,
            "wrist_target_range_deg": [control.joint_min_deg[4], control.joint_max_deg[4]],
            "new_passed": len(rows),
            "placement_rule": task.placement_rule,
            "saved_by_height_and_side": by_height,
            "saved_by_side": dict(Counter(r["side"] for r in rows)),
            "saved_by_origin": dict(Counter(r["height_source"] for r in rows)),
            "transitions": sum(len(ep.actions) for ep in episodes),
            "rejected_ik_attempts": dict(failed),
            "episodes": rows,
        }
        (stage / "placement-audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        stage.rename(output)
    print(
        f"Verified {len(rows)}/100 controlled placements: {by_height}; {loaded.sha256}", flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="nominal linked demos.npz")
    parser.add_argument("--output", type=Path, required=True, help="new dataset directory")
    args = parser.parse_args()
    collect_heights(args.source, args.output)
