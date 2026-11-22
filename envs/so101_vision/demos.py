"""Replay state demonstrations and store aligned RGB and privileged observations."""

import json
from dataclasses import asdict, replace
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.lib.format import open_memmap

from agent.replay import GoalEpisode
from envs.so101_state.demos import DemoDataset, DemoEpisode
from envs.so101_state.env import SO101_TASK, SO101GoalEnv
from envs.so101_state.simulation import DEFAULT_SCENE
from envs.so101_vision.env import SO101VisionEnv
from envs.so101_vision.observation import (
    CAMERAS,
    DEPTH_CONFIG,
    DEPTH_MAX_MM,
    DEPTH_SHAPE,
    PROPRIO_DIM,
    RGB_SHAPE,
)
from envs.so101_vision.randomization import VISUAL_DR_RANGES
from envs.so101_vision.scene import LEGACY_RENDER_CONFIG, saved_camera_geometry

DATA_FILES = ("state.npz", "rgb.npy", "proprio.npy")


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _check_demos(dataset: DemoDataset, env: SO101GoalEnv) -> None:
    control = json.loads(json.dumps(asdict(env.control_config)))
    for episode in dataset.episodes:
        episode.validate(env.goal_spec)
        if episode.metadata.get("initial_yaw_range_deg", 0.0) != env.task.initial_yaw_range_deg:
            raise ValueError("demo reset yaw range differs from the training environment")
        if (
            episode.metadata.get("goal_type") != "frame"
            or episode.metadata.get("action_mode") != env.control_config.joint_action_mode
            or episode.metadata.get("control_config") != control
            or not episode.terminated[-1]
        ):
            raise ValueError("expected successful frame demonstrations with matching joint control")


def _replay_episode(env, demo, rgb=None, proprio=None, depth=None) -> DemoEpisode:
    seed = int(demo.metadata["seed"])
    observation, info = env.reset(seed=seed)
    if not (
        np.array_equal(observation["desired_goal"], demo.desired_goal)
        and np.allclose(observation["achieved_goal"], demo.achieved_goals[0], atol=1e-6, rtol=0)
        and all(
            np.isclose(info[key], demo.metadata.get(f"reset_{key}", 0.0), rtol=0, atol=1e-7)
            for key in ("cube_yaw_deg", "frame_yaw_deg")
        )
    ):
        raise ValueError(f"demo {seed} reset does not match the recorded cube and frame")
    states, achieved, rewards = [], [], []
    terminated = truncated = False
    for step in range(len(demo.actions) + 1):
        if rgb is not None:
            rgb[step] = observation["actor"]["rgb"]
            proprio[step] = observation["actor"]["proprio"]
        if depth is not None:
            image = observation["actor"]["depth"]
            if not np.any((image > 0) & (image < DEPTH_MAX_MM)):
                raise ValueError(f"demo {seed} step {step} has no usable external depth")
            depth[step] = image
        states.append(observation["observation"])
        achieved.append(observation["achieved_goal"])
        if terminated or truncated or step == len(demo.actions):
            break
        observation, reward, terminated, truncated, info = env.step(demo.actions[step])
        rewards.append(reward)
    if not (terminated and info["picked"]):
        raise ValueError(f"demo {seed} did not finish with a successful frame placement")
    if rgb is not None and step != len(demo.actions):
        raise ValueError(f"demo {seed} ended at a different step during RGB capture")
    terminal = np.zeros(step, dtype=np.float32)
    terminal[-1] = 1
    return DemoEpisode(
        np.stack(states),
        np.stack(achieved),
        demo.desired_goal,
        demo.actions[:step],
        np.asarray(rewards, dtype=np.float32),
        terminal,
        {
            **demo.metadata,
            "scene": DEFAULT_SCENE,
            "final_error_m": info["goal_distance_m"],
            "max_cube_height_m": info["max_cube_height_m"],
        },
    )


def replay_demos(
    source: Path, output: Path, *, visual_dr: bool = False, external_depth: bool = False
) -> dict:
    if output.exists():
        raise FileExistsError(output)
    dataset = DemoDataset.load(source)
    control = dataset.control_config
    task = replace(
        SO101_TASK,
        initial_yaw_range_deg=dataset.episodes[0].metadata.get("initial_yaw_range_deg", 0.0),
    )
    # Find the current terminal step before allocating RGB for each episode.
    with SO101GoalEnv(control=control, task=task) as env:
        _check_demos(dataset, env)
        demos = [_replay_episode(env, demo) for demo in dataset.episodes]
    transitions = sum(len(demo.actions) for demo in demos)
    count = transitions + len(demos)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".vision-demos-") as temporary:
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        rgb = open_memmap(stage / "rgb.npy", "w+", np.uint8, (count, *RGB_SHAPE))
        proprio = open_memmap(stage / "proprio.npy", "w+", np.float32, (count, PROPRIO_DIM))
        depth = (
            open_memmap(stage / "depth.npy", "w+", np.int16, (count, *DEPTH_SHAPE))
            if external_depth
            else None
        )
        episodes, start = [], 0
        with SO101VisionEnv(
            task=task, control=control, visual_dr=visual_dr, external_depth=external_depth
        ) as env:
            for index, demo in enumerate(demos, 1):
                stop = start + len(demo.actions) + 1
                episodes.append(
                    _replay_episode(
                        env,
                        demo,
                        rgb[start:stop],
                        proprio[start:stop],
                        depth[start:stop] if external_depth else None,
                    )
                )
                start = stop
                if index % 10 == 0:
                    print(f"Rendered and verified {index}/{len(demos)} demos", flush=True)
        rgb.flush()
        proprio.flush()
        files = DATA_FILES
        if depth is not None:
            depth.flush()
            files += ("depth.npy",)
        DemoDataset(tuple(episodes)).save(stage / "state.npz")
        report = {
            "schema_version": 2 if external_depth else 1,
            "external_depth": DEPTH_CONFIG if external_depth else None,
            "scene": DEFAULT_SCENE,
            "camera_geometry": env.camera_geometry,
            "initial_yaw_range_deg": task.initial_yaw_range_deg,
            "render_config": env.render_config,
            "visual_dr": VISUAL_DR_RANGES if visual_dr else None,
            "control_config": asdict(control),
            "source_sha256": _sha256(source),
            "episodes": len(episodes),
            "successful_placements": len(episodes),
            "transitions": transitions,
            "camera_order": list(CAMERAS),
            "rgb_shape": list(RGB_SHAPE),
            "proprio_dim": PROPRIO_DIM,
            "files": {name: _sha256(stage / name) for name in files},
            "episode_steps": [len(episode.actions) for episode in episodes],
        }
        (stage / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(output)
    return report


def load_demos(path: Path, env: SO101VisionEnv) -> tuple[tuple[GoalEpisode, ...], dict]:
    report = json.loads((path / "validation.json").read_text())
    if (
        report["schema_version"] not in (1, 2)
        or report.get("scene", DEFAULT_SCENE) != DEFAULT_SCENE
        or report["camera_order"] != list(CAMERAS)
        or report["rgb_shape"] != list(RGB_SHAPE)
        or report["proprio_dim"] != PROPRIO_DIM
    ):
        raise ValueError("unexpected vision demo observation schema")
    if (
        "camera_geometry" not in report
        or saved_camera_geometry(report["camera_geometry"]) != env.camera_geometry
    ):
        raise ValueError("vision demo camera geometry must match the training environment")
    if report.get("render_config", LEGACY_RENDER_CONFIG) != env.render_config:
        raise ValueError(
            "vision demo rendering and scene appearance must match the training environment"
        )
    if report.get("initial_yaw_range_deg", 0.0) != env.task.initial_yaw_range_deg:
        raise ValueError("vision demo reset yaw must match the training environment")
    expected_dr = env.randomization.ranges if env.randomization is not None else None
    if report.get("visual_dr") != expected_dr:
        raise ValueError("vision demo camera DR must match the training environment")
    has_depth = report["schema_version"] == 2
    if report.get("external_depth") != (DEPTH_CONFIG if has_depth else None) or (
        env.external_depth and not has_depth
    ):
        raise ValueError("missing or incompatible external depth in vision demos")
    files = DATA_FILES + (("depth.npy",) if has_depth else ())
    if report["files"] != {name: _sha256(path / name) for name in files}:
        raise ValueError("vision demo files do not match their validation report")
    dataset = DemoDataset.load(path / "state.npz")
    _check_demos(dataset, env)
    if report["successful_placements"] != len(dataset.episodes):
        raise ValueError("vision demo count does not match the validation report")
    rgb = np.load(path / "rgb.npy", mmap_mode="r", allow_pickle=False)
    proprio = np.load(path / "proprio.npy", mmap_mode="r", allow_pickle=False)
    count = sum(len(episode.actions) + 1 for episode in dataset.episodes)
    depth = (
        np.load(path / "depth.npy", mmap_mode="r", allow_pickle=False)
        if env.external_depth
        else None
    )
    if depth is not None and (depth.shape != (count, *DEPTH_SHAPE) or depth.dtype != np.int16):
        raise ValueError("vision demo depth does not match the actor input")
    if (
        rgb.shape != (count, *RGB_SHAPE)
        or rgb.dtype != np.uint8
        or proprio.shape != (count, PROPRIO_DIM)
        or proprio.dtype != np.float32
        or not np.isfinite(proprio).all()
    ):
        raise ValueError("vision demo observations do not match the actor input")
    episodes, start = [], 0
    for episode in dataset.episodes:
        stop = start + len(episode.actions) + 1
        actor = {"rgb": rgb[start:stop], "proprio": proprio[start:stop]}
        if depth is not None:
            actor["depth"] = depth[start:stop]
        episodes.append(
            replace(
                episode.goal_episode(),
                reward_offsets=-env.command_change_cost(episode.observations[1:]),
                actor_observations=actor,
            )
        )
        start = stop
    return tuple(episodes), report
