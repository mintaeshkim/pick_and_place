"""Read the source demonstrations, render the shared RGB-D cache, and load it for training."""

import json
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, BinaryIO

import numpy as np
from numpy.lib.format import open_memmap
from numpy.typing import NDArray

from config import (
    DEFAULT_SCENE,
    LEGACY_RENDER_CONFIG,
    LEGACY_XML,
    SO101_GOAL_SPEC,
    SYSID_XML,
    ControlConfig,
    GoalSpec,
)
from rl.replay import GoalEpisode
from task.dr import VISUAL_DR_RANGES
from task.env import SO101_CONTROL, SO101_TASK, FrameEnv, VisualFrameEnv
from task.observations import (
    CAMERAS,
    DEPTH_CONFIG,
    DEPTH_MAX_MM,
    DEPTH_SHAPE,
    PROPRIO_DIM,
    RGB_SHAPE,
)
from task.world import ASSETS, saved_camera_geometry

DEMO_SCHEMA_VERSION = 2
DATA_FILES = ("state.npz", "rgb.npy", "proprio.npy")


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


class DemoError(ValueError):
    """The source or cache does not match the training recipe."""


class PlacementMiss(ValueError):
    """The recorded actions ran out without placing; a mismatched reset is a separate error."""


@dataclass(frozen=True, slots=True)
class DemoEpisode:
    observations: NDArray
    achieved_goals: NDArray
    desired_goal: NDArray
    actions: NDArray
    rewards: NDArray
    terminated: NDArray
    metadata: dict[str, Any]

    def validate(self, spec: GoalSpec | None = None) -> None:
        spec = spec or SO101_GOAL_SPEC
        steps = len(self.actions)
        if not 1 <= steps <= spec.horizon:
            raise ValueError("demo length must be between one step and the episode horizon")
        expected = {
            "observations": (steps + 1, spec.observation_dim),
            "achieved_goals": (steps + 1, spec.goal_dim),
            "desired_goal": (spec.goal_dim,),
            "actions": (steps, spec.action_dim),
            "rewards": (steps,),
            "terminated": (steps,),
        }
        for name, shape in expected.items():
            value = np.asarray(getattr(self, name))
            if value.shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must contain finite values")
        if np.max(np.abs(self.actions)) > 1.0 + 1e-5:
            raise ValueError("demo actions must be normalized to [-1, 1]")
        if np.any(self.terminated[:-1]) or self.terminated[-1] not in (0, 1):
            raise ValueError("demo termination may only occur at the last step")
        if self.metadata.get("source") not in ("sim", "real"):
            raise ValueError("demo metadata source must be sim or real")

    def for_replay(self, env: FrameEnv, actor_observations=None) -> GoalEpisode:
        """Use the same command-change cost for state, RGB and RGB-D replay."""
        return GoalEpisode(
            np.asarray(self.observations, dtype=np.float32),
            np.asarray(self.achieved_goals, dtype=np.float32),
            np.asarray(self.desired_goal, dtype=np.float32),
            np.asarray(self.actions, dtype=np.float32),
            np.asarray(self.terminated, dtype=np.float32),
            reward_offsets=-env.command_change_cost(self.observations[1:]),
            actor_observations=actor_observations,
        )


@dataclass(frozen=True, slots=True)
class DemoDataset:
    episodes: tuple[DemoEpisode, ...]

    def __post_init__(self) -> None:
        if not self.episodes:
            raise ValueError("demo dataset cannot be empty")
        for episode in self.episodes:
            episode.validate()

    @property
    def task_config(self):
        models = {ep.metadata.get("robot_xml", LEGACY_XML) for ep in self.episodes}
        if len(models) != 1 or not models <= {LEGACY_XML, SYSID_XML}:
            raise DemoError("expected demonstrations from one known robot XML")
        return replace(
            SO101_TASK,
            robot_xml=models.pop(),
            initial_yaw_range_deg=self.episodes[0].metadata.get("initial_yaw_range_deg", 0.0),
        )

    @property
    def control_config(self) -> ControlConfig:
        saved = self.episodes[0].metadata.get("control_config", {})
        values = {
            name: tuple(value) if isinstance(getattr(SO101_CONTROL, name), tuple) else value
            for name, value in saved.items()
        }
        return replace(SO101_CONTROL, **values)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            schema_version=np.array(DEMO_SCHEMA_VERSION, dtype=np.int64),
            lengths=np.array([len(episode.actions) for episode in self.episodes]),
            observations=np.concatenate([episode.observations for episode in self.episodes]),
            achieved_goals=np.concatenate([episode.achieved_goals for episode in self.episodes]),
            desired_goals=np.stack([episode.desired_goal for episode in self.episodes]),
            actions=np.concatenate([episode.actions for episode in self.episodes]),
            rewards=np.concatenate([episode.rewards for episode in self.episodes]),
            terminated=np.concatenate([episode.terminated for episode in self.episodes]),
            metadata_json=np.array(
                json.dumps([episode.metadata for episode in self.episodes], sort_keys=True)
            ),
        )

    @classmethod
    def load(cls, path: str | Path | BinaryIO) -> "DemoDataset":
        names = (
            "observations",
            "achieved_goals",
            "desired_goals",
            "actions",
            "rewards",
            "terminated",
        )
        with np.load(path, allow_pickle=False) as payload:
            if int(payload["schema_version"]) != DEMO_SCHEMA_VERSION:
                raise ValueError("unsupported demo dataset schema")
            metadata = json.loads(str(payload["metadata_json"]))
            columns = [payload[name] for name in names]
            lengths = payload["lengths"]
            if (
                lengths.shape != (len(metadata),)
                or not len(lengths)
                or not np.issubdtype(lengths.dtype, np.integer)
                or np.any(lengths < 1)
            ):
                raise ValueError("invalid demo episode lengths")
            for index, name in enumerate(names):
                if name == "desired_goals":
                    continue
                ends = np.cumsum(lengths + (name in ("observations", "achieved_goals")))
                if ends[-1] != len(columns[index]):
                    raise ValueError(f"demo episode lengths do not match {name}")
                columns[index] = np.split(columns[index], ends[:-1])
        episodes = tuple(
            DemoEpisode(*values, metadata=info)
            for values, info in zip(zip(*columns, strict=True), metadata, strict=True)
        )
        return cls(episodes)

    def check_frame(self, control: ControlConfig, yaw_range: float) -> None:
        expected_control = json.loads(json.dumps(asdict(control)))
        for episode in self.episodes:
            info = episode.metadata
            if info.get("initial_yaw_range_deg", 0.0) != yaw_range:
                raise DemoError("demo reset yaw range differs from the training environment")
            if (
                info.get("goal_type") != "frame"
                or info.get("action_mode") != control.joint_action_mode
                or info.get("control_config") != expected_control
                or not episode.terminated[-1]
            ):
                raise DemoError(
                    "expected successful frame demonstrations with matching joint control"
                )


@dataclass(frozen=True, slots=True)
class DemoSource:
    """The decoded source and the digest of the very same bytes, reused throughout a stage."""

    path: Path
    dataset: DemoDataset
    sha256: str

    @classmethod
    def load(cls, path: Path) -> "DemoSource":
        if not path.is_file():
            raise DemoError(f"Missing {path}. Run 'python train.py demos' first.")
        raw = path.read_bytes()
        dataset = DemoDataset.load(BytesIO(raw))
        if len(dataset.episodes) != 100 or not all(
            ep.metadata["source"] == "sim" and ep.metadata.get("scene") == DEFAULT_SCENE
            for ep in dataset.episodes
        ):
            raise DemoError(f"Expected 100 successful simulated frame demonstrations in {path}.")
        control = dataset.control_config
        delays = (*control.joint_command_latency_s, control.gripper_command_latency_s)
        if control.fps != 25 or any(delay != 0.04 for delay in delays):
            raise DemoError("The final recipe needs 25 Hz demos with a 40 ms command delay.")
        dataset.check_frame(control, SO101_TASK.initial_yaw_range_deg)
        robot = dataset.task_config.robot_xml
        if robot != LEGACY_XML:
            xml_hash = checksum(ASSETS / "robotstudio_so101" / robot)
            if any(ep.metadata.get("robot_xml_sha256") != xml_hash for ep in dataset.episodes):
                raise DemoError("demo robot XML checksum differs from the training model")
        return cls(path, dataset, sha256(raw).hexdigest())

    @property
    def views(self) -> Path:
        return self.path.parent / "rgbd"

    def view_manifest(self) -> dict:
        """Check the cache belongs to this source before claiming a new training directory."""
        manifest = self.views / "validation.json"
        if not manifest.is_file():
            raise DemoError(f"Missing {manifest}. Prepare demos with 'python train.py demos'.")
        report = json.loads(manifest.read_text())
        count = len(self.dataset.episodes)
        if (
            report.get("source_sha256") != self.sha256
            or report.get("episodes") != count
            or report.get("successful_placements") != count
            or report.get("external_depth") != DEPTH_CONFIG
        ):
            raise DemoError(f"{self.views} does not match the RGB-D demos. Use a new --data-dir.")
        return report


def render_demos(source: DemoSource) -> dict:
    """Replay each demo once for its terminal step, then with cameras on to save its views."""
    output = source.views
    if output.exists():
        raise FileExistsError(output)
    dataset = source.dataset
    control = dataset.control_config
    task = dataset.task_config
    # Find the current terminal step before allocating RGB for each episode.
    with FrameEnv(control=control, task=task) as env:
        demos = [_replay_episode(env, demo) for demo in dataset.episodes]
    transitions = sum(len(demo.actions) for demo in demos)
    count = transitions + len(demos)
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=output.parent, prefix=".vision-demos-") as temporary,
        ExitStack() as mappings,
    ):
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        rgb = open_memmap(stage / "rgb.npy", "w+", np.uint8, (count, *RGB_SHAPE))
        mappings.callback(rgb._mmap.close)
        proprio = open_memmap(stage / "proprio.npy", "w+", np.float32, (count, PROPRIO_DIM))
        mappings.callback(proprio._mmap.close)
        depth = open_memmap(stage / "depth.npy", "w+", np.int16, (count, *DEPTH_SHAPE))
        mappings.callback(depth._mmap.close)
        episodes, start = [], 0
        with VisualFrameEnv(task=task, control=control, visual_dr=True, external_depth=True) as env:
            for index, demo in enumerate(demos, 1):
                stop = start + len(demo.actions) + 1
                episodes.append(
                    _replay_episode(
                        env,
                        demo,
                        rgb[start:stop],
                        proprio[start:stop],
                        depth[start:stop],
                    )
                )
                start = stop
                if index % 10 == 0:
                    print(f"Rendered and verified {index}/{len(demos)} demos", flush=True)
        rgb.flush()
        proprio.flush()
        depth.flush()
        # Windows cannot rename the directory while its mapped files are open.
        # ExitStack also closes them before temporary-directory cleanup on error.
        mappings.close()
        DemoDataset(tuple(episodes)).save(stage / "state.npz")
        report = {
            "schema_version": 2,
            "external_depth": DEPTH_CONFIG,
            "scene": DEFAULT_SCENE,
            "robot_xml": task.robot_xml,
            "camera_geometry": env.camera_geometry,
            "initial_yaw_range_deg": task.initial_yaw_range_deg,
            "render_config": env.render_config,
            "visual_dr": VISUAL_DR_RANGES,
            "control_config": asdict(control),
            "source_sha256": source.sha256,
            "episodes": len(episodes),
            "successful_placements": len(episodes),
            "transitions": transitions,
            "camera_order": list(CAMERAS),
            "rgb_shape": list(RGB_SHAPE),
            "proprio_dim": PROPRIO_DIM,
            "files": {name: checksum(stage / name) for name in (*DATA_FILES, "depth.npy")},
            "episode_steps": [len(episode.actions) for episode in episodes],
        }
        (stage / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(output)
    return report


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
    if not (terminated and info["is_success"] and info["picked"]):
        raise PlacementMiss(f"demo {seed} did not finish with a successful frame placement")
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


def load_views(path: Path, env: VisualFrameEnv, report: dict) -> tuple[GoalEpisode, ...]:
    """Check the camera contract and file hashes, then slice the cache into replay episodes."""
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
    if report.get("robot_xml", LEGACY_XML) != env.task.robot_xml:
        raise ValueError("vision demo robot XML must match the training environment")
    expected_dr = env.randomization.ranges if env.randomization is not None else None
    if report.get("visual_dr") != expected_dr:
        raise ValueError("vision demo camera DR must match the training environment")
    has_depth = report["schema_version"] == 2
    if report.get("external_depth") != (DEPTH_CONFIG if has_depth else None) or (
        env.external_depth and not has_depth
    ):
        raise ValueError("missing or incompatible external depth in vision demos")
    files = DATA_FILES + (("depth.npy",) if has_depth else ())
    if report["files"] != {name: checksum(path / name) for name in files}:
        raise ValueError("vision demo files do not match their validation report")
    dataset = DemoDataset.load(path / "state.npz")
    dataset.check_frame(env.control_config, env.task.initial_yaw_range_deg)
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
        episodes.append(episode.for_replay(env, actor))
        start = stop
    return tuple(episodes)
