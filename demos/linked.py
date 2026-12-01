"""Replay certified horizontal demos with the five-action pan-linked wrist controller."""

import argparse
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from config import CONTROLLED_PLACEMENT, HORIZONTAL_ROLL_OFFSET_DEG
from demos.dataset import DemoDataset, DemoError, DemoSource, _replay_episode, checksum
from demos.grasp_quality import measure_grasp, reject_grasp
from task.env import FrameEnv


def convert(source_path: Path, output: Path) -> None:
    source = DemoSource.load(source_path, require_sysid=True)
    original = json.loads(source_path.with_name("placement-audit.json").read_text())
    task = source.dataset.task_config
    if (
        original["dataset_sha256"] != source.sha256
        or original["new_passed"] != 100
        or source.dataset.control_config.link_wrist_to_pan
        or task.home_wrist_roll_deg != HORIZONTAL_ROLL_OFFSET_DEG
        or not task.exclude_far_starts
        or task.placement_rule != CONTROLLED_PLACEMENT
    ):
        raise DemoError("expected the certified three-side horizontal six-action dataset")
    if output.exists():
        raise FileExistsError(output)
    control = replace(source.dataset.control_config, link_wrist_to_pan=True)
    episodes, rows = [], []
    with FrameEnv(task=task, control=control) as env:
        for old, audit in zip(source.dataset.episodes, original["episodes"], strict=True):
            seed, side = old.metadata["seed"], old.metadata["collection_side"]
            if (seed, side, "pass") != (audit["seed"], audit["side"], audit["reason"]):
                raise DemoError("source audit does not match the demo reset")
            projected = replace(
                old,
                actions=old.actions[:, [0, 1, 2, 3, 5]],
                metadata={
                    **old.metadata,
                    "action_mode": control.joint_action_mode,
                    "control_config": asdict(control),
                },
            )
            # Do not keep six-action rewards, states, termination times or contact measurements.
            ep = _replay_episode(env, projected)
            m = ep.metadata
            cut = len(old.actions) - len(ep.actions)
            if cut:
                phases = m["phase_steps"].copy()
                phases["retreat"] -= cut
                if phases["retreat"] <= 0:
                    raise DemoError(f"seed {seed} lost its post-release retreat")
                m["phase_steps"] = phases
            m["grasp_quality"] = measure_grasp(env, ep)
            episodes.append(ep)
            rows.append(
                {
                    "seed": seed,
                    "side": side,
                    "reason": "pass",
                    "last_action_step": len(ep.actions),
                    "lift_step": m["lift_tick"] // env.world.substeps,
                    "release_tick": m["release_tick"],
                    "landing_tick": m["landing_tick"],
                    "confirm_tick": m["confirm_tick"],
                    "release_height_mm": 1000 * m["release_height_m"],
                    "xy_landing_mm": 1000 * m["landing_xy_distance_m"],
                    "grasp_quality_flag": reject_grasp(m["grasp_quality"]),
                }
            )
            if len(episodes) % 20 == 0:
                print(f"Physically replayed and placed {len(episodes)}/100", flush=True)
    counts = dict(Counter(r["side"] for r in rows))
    if counts != {"+y": 40, "-y": 40, "base": 20} or len({r["seed"] for r in rows}) != 100:
        raise DemoError("unexpected seed set or coverage")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "verified"
        stage.mkdir()
        path = stage / "demos.npz"
        DemoDataset(tuple(episodes)).save(path)
        digest = DemoSource.load(path, require_sysid=True).sha256
        report = {
            "dataset_sha256": digest,
            "source_sha256": source.sha256,
            "source_audit_sha256": checksum(source_path.with_name("placement-audit.json")),
            "action_mode": control.joint_action_mode,
            "new_passed": len(rows),
            "placement_rule": task.placement_rule,
            "saved_by_side": counts,
            "transitions": sum(len(ep.actions) for ep in episodes),
            "episodes": rows,
        }
        (stage / "placement-audit.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(output)
    print(f"Verified {len(rows)} linked placements, {counts}: {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="original demos.npz")
    parser.add_argument("--output", type=Path, required=True, help="new dataset directory")
    args = parser.parse_args()
    convert(args.source, args.output)
