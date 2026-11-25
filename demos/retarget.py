"""Replay the original 100 IK demos on the six-axis SysID robot and recover missed placements."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from config import LEGACY_XML, SYSID_XML
from demos.dataset import DemoDataset, DemoSource, PlacementMiss, _replay_episode, checksum
from task.env import FrameEnv
from task.world import ASSETS


def grasp_waypoints(demo):
    """A slower approach with stationary closing and opening, using that demo's own IK poses."""
    phases = demo.metadata["phase_steps"]
    path = demo.observations[:, 9:14].astype(np.float64)
    original = np.cumsum(
        [phases.get(k, 0) for k in ("pregrasp", "descend", "close", "lift", "transport", "place")]
    )
    pre, descend, _, lift, carry, place = path[np.minimum(original, len(path) - 1)]
    # Reach, close at rest, cross the wall, open at rest, then back out.
    knots = np.array([0, 54, 88, 114, 149, 193, 225, 239, 249])
    poses = np.array(
        [path[0], pre, descend, descend, lift, carry, place, place, 0.5 * (carry + place)]
    )
    steps = np.arange(250)
    k = np.minimum(np.searchsorted(knots[1:], steps, side="right"), len(knots) - 2)
    u = (steps - knots[k]) / (knots[k + 1] - knots[k])
    smooth = (u * u * (3 - 2 * u))[:, None]
    return poses[k] + smooth * (poses[k + 1] - poses[k]), np.where(
        (steps >= 90) & (steps < 228), -1.0, 1.0
    )


def track(env, demo, pace=1.0, feedback=0.3, attempts=1, waypoints=False):
    """Track the original measured joint path with new position commands, never set simulator state."""
    world = env.world
    model, data = world.model, world.data
    ids = world.actuators[:5]
    kp = model.actuator_gainprm[ids, 0]
    drag = -model.actuator_biasprm[ids, 2] + model.dof_damping[world.dadr[:5]]
    fps = env.task.fps
    path = demo.observations[:, 9:14].astype(np.float64)  # measured arm angles in degrees
    openings = demo.actions[:, 5]
    if waypoints:
        path, openings = grasp_waypoints(demo)
    # Smooth the reference velocity, not the environment or the issued actions.
    pad = np.pad(path, ((2, 2), (0, 0)), mode="edge")
    velocity = (pad[4:] - pad[:-4]) * (fps * pace / 4)
    horizon = env.goal_spec.horizon
    phase = np.minimum((np.arange(horizon) + 1.5) * pace, len(path) - 1)
    i = phase.astype(int)
    j = np.minimum(i + 1, len(path) - 1)
    mix = (phase - i)[:, None]
    desired = path[i] + mix * (path[j] - path[i])
    speed = velocity[i] + mix * (velocity[j] - velocity[i])
    correction = np.zeros_like(desired)
    for _ in range(attempts):
        env.reset(seed=demo.metadata["seed"])
        actions, residual = [], []
        for step in range(horizon):
            # One 40 ms slot between issue and application; use a motion reference halfway through that interval.
            bias = np.rad2deg(data.qfrc_bias[world.dadr[:5]]) / kp
            target = desired[step] + bias + drag / kp * speed[step] + correction[step]
            target += feedback * (desired[step] - world.joint_state()[:5])
            delta = target - env.joint_controller.target_deg
            n = int(step * pace)
            opening = openings[n] if n < len(openings) else 1.0
            action = np.r_[np.clip(delta / env.codec.max_delta_deg, -1, 1), opening].astype(
                np.float32
            )
            actions.append(action)
            _, _, placed, timeout, _ = env.step(action)
            if placed:
                return np.stack(actions)
            residual.append(
                desired[max(0, step - 1)]
                + speed[max(0, step - 1)] * (0.5 / fps)
                - world.joint_state()[:5]
            )
            if timeout:
                break
        # Iterative learning control: correct repeatable tracking errors on the NEXT reset.
        # Advance the low-pass correction to account for queue and servo response.
        error = np.pad(residual, ((0, 4), (0, 0)), mode="edge")
        correction = np.clip(
            correction + 0.5 * sum(error[k : k + horizon] for k in range(5)) / 5, -20, 20
        )
    return None


def write_report(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def prepare(source_path, output):
    source = DemoSource.load(source_path)
    data = source.dataset
    seeds = [d.metadata["seed"] for d in data.episodes]
    if data.task_config.robot_xml != LEGACY_XML or len(set(seeds)) != 100:
        raise ValueError("expected 100 unique seeds recorded on the legacy robot")
    output.mkdir(parents=True, exist_ok=False)
    task = replace(data.task_config, robot_xml=SYSID_XML)
    accepted, rows = {}, []
    with (
        FrameEnv(task=data.task_config, control=data.control_config) as old,
        FrameEnv(task=task, control=data.control_config) as env,
    ):
        for demo in data.episodes:
            seed = demo.metadata["seed"]
            _replay_episode(old, demo)  # sanity check: exactly the same commands on 250/5
            try:
                accepted[seed] = _replay_episode(env, demo)
            except PlacementMiss:
                pass
            rows.append(
                {
                    "seed": seed,
                    "side": demo.metadata["collection_side"],
                    "placed": seed in accepted,
                    "lifted": bool(env.picked),
                }
            )
        xml = ASSETS / "robotstudio_so101"
        audit = {
            "source_sha256": source.sha256,
            "original_xml_sha256": checksum(xml / LEGACY_XML),
            "robot_xml": SYSID_XML,
            "robot_xml_sha256": checksum(xml / SYSID_XML),
            "old_placed": 100,
            "trials": 100,
            "new_placed": len(accepted),
            "episodes": rows,
            "protocol": "same reset, recorded actions only, no appended holds; nominal physics",
        }
        write_report(output / "replay.json", audit)
        print(f"Unchanged actions: 250/5 100/100; SysID {len(accepted)}/100", flush=True)
        methods = {}
        for index, demo in enumerate(data.episodes, 1):
            seed = demo.metadata["seed"]
            method = "unchanged_replay"
            if seed not in accepted:
                for pace, feedback in (
                    (1.0, 0.3),
                    (0.95, 0.3),
                    (1.05, 0.3),
                    (0.9, 0.0),
                    (1.1, 0.0),
                ):
                    actions = track(env, demo, pace, feedback, attempts=5)
                    if actions is not None:
                        accepted[seed] = _replay_episode(env, replace(demo, actions=actions))
                        method = f"joint_path:pace={pace},feedback={feedback}"
                        break
            if seed not in accepted:
                for pace in (1.0, 1.05, 1.12):
                    actions = track(env, demo, pace=pace, attempts=5, waypoints=True)
                    if actions is not None:
                        accepted[seed] = _replay_episode(env, replace(demo, actions=actions))
                        method = f"grasp_waypoints:pace={pace}"
                        break
            if seed not in accepted:
                print(f"Missing seed {seed} ({demo.metadata['collection_side']})", flush=True)
                continue
            item = accepted[seed]
            # Phase timings belong to the original IK script, not its retimed replay.
            item.metadata.pop("phase_steps", None)
            item.metadata.update(
                robot_xml=SYSID_XML,
                actuator_kp=env.world.model.actuator_gainprm[:, 0].tolist(),
                actuator_kv=(-env.world.model.actuator_biasprm[:, 2]).tolist(),
                collection_method=method,
                source_demo_sha256=source.sha256,
                robot_xml_sha256=audit["robot_xml_sha256"],
            )
            methods[seed] = method
            if index % 10 == 0:
                print(f"Processed {index}/100 source resets; {len(methods)} verified", flush=True)
        if len(accepted) != 100:
            raise ValueError(
                f"Only {len(accepted)}/100 original seeds placed; no training dataset published"
            )
        result = DemoDataset(tuple(accepted[s] for s in seeds))
        # Independent complete replay; never copy the old observations.
        for demo in result.episodes:
            observed = _replay_episode(env, demo)
            if not np.array_equal(observed.observations, demo.observations):
                raise ValueError(f"not reproducible: {demo.metadata['seed']}")
        path = output / "demos.npz"
        result.save(path)
        loaded = DemoSource.load(path)
        if loaded.dataset.task_config != task:
            raise ValueError("published demos identify the wrong model")
        report = {
            "source_sha256": source.sha256,
            "demo_sha256": loaded.sha256,
            "robot_xml": SYSID_XML,
            "robot_xml_sha256": audit["robot_xml_sha256"],
            "episodes": 100,
            "verified_placements": 100,
            "transitions": sum(len(d.actions) for d in result.episodes),
            "saved_by_side": dict(Counter(d.metadata["collection_side"] for d in result.episodes)),
            "saved_by_method": dict(Counter(methods.values())),
            "episodes_by_seed": methods,
        }
        write_report(output / "demos.collection.json", report)
        print(
            f"Verified 100/100; {report['transitions']} transitions; SHA-256 {loaded.sha256}",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)
