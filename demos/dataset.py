"""Read the source demonstrations, render the shared RGB-D cache, and load it for training."""

import json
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
    CONTROLLED_PLACEMENT,
    DEFAULT_SCENE,
    LEGACY_PLACEMENT,
    LEGACY_RENDER_CONFIG,
    LEGACY_XML,
    ORDERED_PLACEMENT,
    SO101_GOAL_SPEC,
    SYSID_XML,
    TABLE_HEIGHTS_MM,
    ControlConfig,
    GoalSpec,
)
from rl.replay import GoalEpisode
from task.dr import VISUAL_DR_RANGES
from task.env import ARCHIVED_TASK, SO101_CONTROL, SO101_TASK, FrameEnv, VisualFrameEnv
from task.observations import (
    CAMERAS,
    DEPTH_CONFIG,
    DEPTH_MAX_MM,
    DEPTH_SHAPE,
    MASK_CONFIG,
    MASK_SHAPE,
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


class PlacementMiss(DemoError):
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

    def reset_in(self, env):
        options = (
            {"table_height_mm": self.metadata["table_height_mm"]}
            if "table_height_mm" in self.metadata
            else None
        )
        return env.reset(seed=int(self.metadata["seed"]), options=options)

    def validate(self, spec: GoalSpec | None = None) -> None:
        if spec is None:
            control = ControlConfig(**self.metadata.get("control_config", {}))
            spec = replace(SO101_GOAL_SPEC, action_dim=control.action_dim)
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
        if self.actions.shape[1] != env.goal_spec.action_dim:
            raise DemoError("demo action width differs from this controller")
        if self.metadata.get("placement_rule", LEGACY_PLACEMENT) != env.task.placement_rule:
            raise DemoError(
                "demo placement rule differs; replay its actions before using its labels"
            )
        if self.observations.shape[1] != env.goal_spec.observation_dim:
            raise DemoError(
                "demo observation width differs; replay its actions in this environment"
            )
        return GoalEpisode(
            np.asarray(self.observations, dtype=np.float32),
            np.asarray(self.achieved_goals, dtype=np.float32),
            np.asarray(self.desired_goal, dtype=np.float32),
            np.asarray(self.actions, dtype=np.float32),
            np.asarray(self.terminated, dtype=np.float32),
            reward_offsets=-env.command_change_cost(self.observations[1:]),
            actor_observations=actor_observations,
            rewards=self.rewards if env.task.placement_rule == CONTROLLED_PLACEMENT else None,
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
    def replay_physics(self):
        flags = {ep.metadata.get("demo_physics_dr", False) for ep in self.episodes}
        if len(flags) != 1:
            raise DemoError("mixed nominal and randomized demo physics")
        enabled = flags.pop()
        return {"dynamics_dr": enabled, "actuator_dr": enabled}

    @property
    def task_config(self):
        models = {ep.metadata.get("robot_xml", LEGACY_XML) for ep in self.episodes}
        if len(models) != 1 or not models <= {LEGACY_XML, SYSID_XML}:
            raise DemoError("expected demonstrations from one known robot XML")
        rules = {ep.metadata.get("placement_rule", LEGACY_PLACEMENT) for ep in self.episodes}
        if len(rules) != 1 or not rules <= {
            LEGACY_PLACEMENT,
            ORDERED_PLACEMENT,
            CONTROLLED_PLACEMENT,
        }:
            raise DemoError("expected demonstrations from one known placement rule")
        layouts = {ep.metadata.get("exclude_far_starts", False) for ep in self.episodes}
        if len(layouts) != 1:
            raise DemoError("all demos must use the same reset workspace")
        homes = {ep.metadata.get("home_wrist_roll_deg", 0.0) for ep in self.episodes}
        if len(homes) != 1:
            raise DemoError("all demos must use the same wrist home")
        fixed = {ep.metadata.get("fixed_frame", False) for ep in self.episodes}
        if len(fixed) != 1:
            raise DemoError("mixed fixed and historical frame layouts")
        levels = {tuple(ep.metadata.get("table_heights_mm", (0,))) for ep in self.episodes}
        if len(levels) != 1 or not levels <= {(0,), TABLE_HEIGHTS_MM}:
            raise DemoError("all demos must declare the same tabletop distribution")
        heights = levels.pop()
        if any(
            ep.metadata.get("table_height_mm", 0 if heights == (0,) else None) not in heights
            for ep in self.episodes
        ):
            raise DemoError("demo is missing its valid reset height")
        return replace(
            SO101_TASK if fixed.pop() else ARCHIVED_TASK,
            table_heights_mm=heights,
            home_wrist_roll_deg=homes.pop(),
            robot_xml=models.pop(),
            placement_rule=rules.pop(),
            exclude_far_starts=layouts.pop(),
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
                or {"link_wrist_to_pan": False, **(info.get("control_config") or {})}
                != expected_control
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
    def load(cls, path: Path, *, for_training: bool = False) -> "DemoSource":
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
        expected_robot = LEGACY_XML if dataset.task_config.fixed_frame else SYSID_XML
        if for_training and robot != expected_robot:
            if dataset.task_config.fixed_frame:
                raise DemoError("The fixed frame uses cube demos from the 250/5 robot XML.")
            raise DemoError("New training requires SysID demos from the cube scene.")
        if robot != LEGACY_XML or dataset.task_config.fixed_frame:
            xml_hash = checksum(ASSETS / "robotstudio_so101" / robot)
            if any(ep.metadata.get("robot_xml_sha256") != xml_hash for ep in dataset.episodes):
                raise DemoError("demo robot XML checksum differs from the training model")
        return cls(path, dataset, sha256(raw).hexdigest())

    @property
    def views(self) -> Path:
        return self.path.parent / "rgbd"

    @property
    def mask_views(self) -> Path:
        return self.path.parent / "rgb-goalmask"

    @property
    def training_task(self):
        task = self.dataset.task_config
        return replace(
            task, placement_rule=LEGACY_PLACEMENT if task.fixed_frame else ORDERED_PLACEMENT
        )

    def view_manifest(self, rule=None, *, goal_mask=False) -> dict:
        """Check the cache belongs to this source before claiming a new training directory."""
        folder = self.mask_views if goal_mask else self.views
        manifest = folder / "validation.json"
        if not manifest.is_file():
            command = "python train.py demos --direct" if goal_mask else "python train.py demos"
            raise DemoError(
                f"Missing {manifest}. Prepare demos with '{command} --data-dir {self.path.parent}'."
            )
        report = json.loads(manifest.read_text())
        count = len(self.dataset.episodes)
        if (
            report.get("source_sha256") != self.sha256
            or report.get("fixed_frame", False) != self.dataset.task_config.fixed_frame
            or report.get("replay_physics", {"dynamics_dr": False, "actuator_dr": False})
            != self.dataset.replay_physics
            or report.get("episodes") != count
            or report.get("successful_placements") != count
            or report.get("external_depth") != (None if goal_mask else DEPTH_CONFIG)
            or report.get("goal_mask") != (MASK_CONFIG if goal_mask else None)
        ):
            kind = "masked RGB" if goal_mask else "RGB-D"
            raise DemoError(f"{folder} does not match the {kind} demos for this source")
        if report.get("placement_rule", LEGACY_PLACEMENT) != (
            rule or self.training_task.placement_rule
        ):
            raise DemoError(
                "Camera cache uses a different placement rule; render in a new --data-dir."
            )
        return report


def audit_stages(
    source: DemoSource, *, observe_phase: bool = False, placement_rule=ORDERED_PLACEMENT
):
    """Replay unmodified actions with nominal physics; never trust a previous terminal label."""
    verified, rows = [], []
    with FrameEnv(
        task=replace(source.training_task, placement_rule=placement_rule),
        control=source.dataset.control_config,
        observe_phase=observe_phase,
        demo_stages=placement_rule == CONTROLLED_PLACEMENT,
        **source.dataset.replay_physics,
    ) as env:
        for demo in source.dataset.episodes:
            try:
                verified.append(_replay_episode(env, demo))
                placed_at = env.steps
            except PlacementMiss:
                placed_at = 0
            p = env.progress
            rows.append(
                {
                    "seed": demo.metadata["seed"],
                    "side": demo.metadata.get("collection_side"),
                    "aligned_at": p.aligned_at,
                    "grasped_at": p.grasped_at,
                    "lifted_at": p.lifted_at,
                    "carried_at": p.carried_at,
                    "placed_at": placed_at,
                    "final_phase": p.phase,
                    "last_retry": p.last_retry,
                }
            )
    counts = {
        name: sum(bool(r[f"{name}_at"]) for r in rows)
        for name in ("aligned", "grasped", "lifted", "carried", "placed")
    }
    return verified, {
        "placement_rule": placement_rule,
        "physics": (
            "seeded dynamics + actuator DR"
            if source.dataset.replay_physics["dynamics_dr"]
            else "nominal"
        ),
        "source_sha256": source.sha256,
        "episodes": len(rows),
        "counts": counts,
        "trials": rows,
    }


def verified_stage_demos(source: DemoSource, *, observe_phase: bool = False):
    episodes, report = audit_stages(source, observe_phase=observe_phase)
    if len(episodes) != report["episodes"]:
        raise DemoError(
            f"Only {len(episodes)}/{report['episodes']} demos pass {ORDERED_PLACEMENT}. "
            "No failed demo was admitted. Inspect them with 'python train.py check-demos'."
        )
    return episodes


def physical_demos(source: DemoSource, rule=LEGACY_PLACEMENT):
    """Replay the original commands, never a stored success flag or a synthetic hold action."""
    task = replace(source.dataset.task_config, placement_rule=rule)
    with FrameEnv(
        task=task, control=source.dataset.control_config, **source.dataset.replay_physics
    ) as env:
        episodes = tuple(_replay_episode(env, ep) for ep in source.dataset.episodes)
    if rule == CONTROLLED_PLACEMENT:
        _verify_placement_audit(source, episodes, env.world.substeps)
    return episodes


def _verify_placement_audit(source, episodes, substeps):
    audit_path = source.path.with_name("placement-audit.json")
    if not audit_path.is_file():
        raise DemoError(f"Missing independent placement audit: {audit_path}")
    audit = json.loads(audit_path.read_text())
    if audit["dataset_sha256"] != source.sha256 or audit["new_passed"] != len(episodes):
        raise DemoError("Audited placement dataset does not match the source")
    for ep, row in zip(episodes, audit["episodes"], strict=True):
        m = ep.metadata
        if not (
            row["reason"] == "pass"
            and m["seed"] == row["seed"]
            and m.get("table_height_mm") == row.get("table_height_mm")
            and len(ep.actions) == row["last_action_step"]
            and all(m[k] == row[k] for k in ("release_tick", "landing_tick", "confirm_tick"))
            and m["lift_tick"] == row["lift_step"] * substeps
            and abs(m["release_height_m"] * 1000 - row["release_height_mm"]) < 1e-6
            and abs(m["landing_xy_distance_m"] * 1000 - row["xy_landing_mm"]) < 1e-6
        ):
            raise DemoError(
                f"Event timing, geometry or actions differ from audit for seed {row['seed']}"
            )


def render_demos(source: DemoSource, *, goal_mask=False, direct_rule=LEGACY_PLACEMENT) -> dict:
    """Replay each demo once for its terminal step, then with cameras on to save its views."""
    output = source.mask_views if goal_mask else source.views
    if output.exists():
        raise FileExistsError(output)
    dataset = source.dataset
    control = dataset.control_config
    task = (
        replace(source.training_task, placement_rule=direct_rule)
        if goal_mask
        else source.training_task
    )
    # Find the current terminal step before allocating RGB for each episode.
    demos = (
        verified_stage_demos(source)
        if task.placement_rule == ORDERED_PLACEMENT
        else physical_demos(source, task.placement_rule)
    )
    transitions = sum(len(demo.actions) for demo in demos)
    count = transitions + len(demos)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".vision-demos-") as temporary:
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        rgb = open_memmap(stage / "rgb.npy", "w+", np.uint8, (count, *RGB_SHAPE))
        proprio = open_memmap(stage / "proprio.npy", "w+", np.float32, (count, PROPRIO_DIM))
        depth = (
            None
            if goal_mask
            else open_memmap(stage / "depth.npy", "w+", np.int16, (count, *DEPTH_SHAPE))
        )
        masks = (
            open_memmap(stage / "goal_mask.npy", "w+", np.uint8, (len(demos), *MASK_SHAPE))
            if goal_mask
            else None
        )
        episodes, start = [], 0
        with VisualFrameEnv(
            task=task,
            control=control,
            visual_dr=True,
            external_depth=not goal_mask,
            goal_mask=goal_mask,
            **dataset.replay_physics,
        ) as env:
            for index, demo in enumerate(demos, 1):
                stop = start + len(demo.actions) + 1
                episodes.append(
                    _replay_episode(
                        env,
                        demo,
                        rgb[start:stop],
                        proprio[start:stop],
                        depth[start:stop] if depth is not None else None,
                        mask=masks[index - 1] if masks is not None else None,
                    )
                )
                if direct_rule == CONTROLLED_PLACEMENT:
                    measured = episodes[-1]
                    for field in ("release_tick", "landing_tick", "confirm_tick"):
                        if measured.metadata[field] != demo.metadata[field]:
                            raise DemoError(
                                f"Rendering changed {field} for seed {demo.metadata['seed']}"
                            )
                    if not np.array_equal(measured.rewards, demo.rewards):
                        raise DemoError("RGB and state demo rewards differ")
                start = stop
                if index % 10 == 0:
                    print(f"Rendered and verified {index}/{len(demos)} demos", flush=True)
        rgb.flush()
        proprio.flush()
        if depth is not None:
            depth.flush()
        if masks is not None:
            masks.flush()
        DemoDataset(tuple(episodes)).save(stage / "state.npz")
        report = {
            "schema_version": 3 if goal_mask else 2,
            "external_depth": None if goal_mask else DEPTH_CONFIG,
            "scene": DEFAULT_SCENE,
            "robot_xml": task.robot_xml,
            "fixed_frame": task.fixed_frame,
            "placement_rule": task.placement_rule,
            "camera_geometry": env.camera_geometry,
            "initial_yaw_range_deg": task.initial_yaw_range_deg,
            "render_config": env.render_config,
            "visual_dr": VISUAL_DR_RANGES,
            "replay_physics": dataset.replay_physics,
            "control_config": asdict(control),
            "source_sha256": source.sha256,
            "episodes": len(episodes),
            "successful_placements": len(episodes),
            "transitions": transitions,
            "camera_order": list(CAMERAS),
            "rgb_shape": list(RGB_SHAPE),
            "proprio_dim": PROPRIO_DIM,
            "files": {
                name: checksum(stage / name)
                for name in (*DATA_FILES, "goal_mask.npy" if goal_mask else "depth.npy")
            },
            "episode_steps": [len(episode.actions) for episode in episodes],
        }
        if goal_mask:
            report["goal_mask"] = MASK_CONFIG
        (stage / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(output)
    return report


def _replay_episode(
    env, demo, rgb=None, proprio=None, depth=None, *, mask=None, finger_contacts=None
) -> DemoEpisode:
    seed = int(demo.metadata["seed"])
    if env.task.home_wrist_roll_deg != demo.metadata.get("home_wrist_roll_deg", 0.0):
        raise ValueError(f"demo {seed} wrist home does not match the replay environment")
    if env.task.fixed_frame != demo.metadata.get("fixed_frame", False):
        raise ValueError(f"demo {seed} frame layout does not match the replay environment")
    observation, info = demo.reset_in(env)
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
        if finger_contacts is not None:
            finger_contacts[step] = observation["finger_contacts"]
        if rgb is not None:
            rgb[step] = observation["actor"]["rgb"]
            proprio[step] = observation["actor"]["proprio"]
        if depth is not None:
            image = observation["actor"]["depth"]
            if not np.any((image > 0) & (image < DEPTH_MAX_MM)):
                raise ValueError(f"demo {seed} step {step} has no usable external depth")
            depth[step] = image
        if mask is not None:
            current = observation["actor"]["goal_mask"]
            if not step:
                mask[:] = current
            elif not np.array_equal(current, mask):
                raise ValueError(f"goal changed during demo {seed}")
        states.append(observation["observation"])
        achieved.append(observation["achieved_goal"])
        if terminated or truncated or step == len(demo.actions):
            break
        last = step + 1 == len(demo.actions)
        kwargs = (
            {"end_of_actions": True}
            if last and env.task.placement_rule == CONTROLLED_PLACEMENT
            else {}
        )
        observation, reward, terminated, truncated, info = env.step(demo.actions[step], **kwargs)
        rewards.append(reward)
    if not (terminated and info["is_success"] and info["picked"]):
        raise PlacementMiss(
            f"demo {seed} did not finish with a successful frame placement: {info.get('placement_failure', '')}"
        )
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
            "placement_rule": env.task.placement_rule,
            "final_error_m": info["goal_distance_m"],
            "max_cube_height_m": info["max_cube_height_m"],
            **{
                k: info[k]
                for k in (
                    "lift_tick",
                    "release_tick",
                    "landing_tick",
                    "confirm_tick",
                    "release_height_m",
                    "landing_xy_distance_m",
                )
                if k in info
            },
        },
    )


def replay_demo_contacts(dataset: DemoDataset, env: FrameEnv) -> list[NDArray]:
    """Label the original RGB cache's exact T+1 physics states, with no new images or actions."""
    contacts = []
    # Use the collection physics (nominal for legacy demos); never resample new physics.
    with FrameEnv(
        task=env.task,
        control=env.control_config,
        critic_finger_contacts=True,
        **dataset.replay_physics,
    ) as physics:
        for ep in dataset.episodes:
            bits = np.empty((len(ep.actions) + 1, 2), dtype=np.uint8)
            replayed = _replay_episode(physics, ep, finger_contacts=bits)
            if not (
                np.array_equal(replayed.actions, ep.actions)
                and np.array_equal(replayed.terminated, ep.terminated)
                and np.array_equal(replayed.rewards, ep.rewards)
                and np.allclose(replayed.observations, ep.observations, atol=1e-6, rtol=0)
                and np.allclose(replayed.achieved_goals, ep.achieved_goals, atol=1e-6, rtol=0)
                and all(
                    replayed.metadata[k] == ep.metadata[k]
                    for k in ("lift_tick", "release_tick", "landing_tick", "confirm_tick")
                )
            ):
                raise DemoError(
                    f"Finger-contact replay differs from cached demo {ep.metadata['seed']}"
                )
            contacts.append(bits)
    return contacts


def contact_audit(demos: tuple[GoalEpisode, ...]) -> dict:
    labels = [episode.finger_contacts for episode in demos]
    bits = np.concatenate(labels)
    counts = np.bincount(bits[:, 0] + 2 * bits[:, 1], minlength=4)
    return {
        "order": ["fixed", "moving"],
        "rows": len(bits),
        "counts": dict(
            zip(("neither", "fixed_only", "moving_only", "both"), counts.tolist(), strict=True)
        ),
        "episodes_with_both": sum(bool(ep.all(axis=1).any()) for ep in labels),
        "sha256": sha256(bits.tobytes()).hexdigest(),
    }


def load_views(path: Path, env: VisualFrameEnv, report: dict) -> tuple[GoalEpisode, ...]:
    """Check the camera contract and file hashes, then slice the cache into replay episodes."""
    if (
        report["schema_version"] not in (1, 2, 3)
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
    if report.get("fixed_frame", False) != env.task.fixed_frame:
        raise ValueError("vision demo frame layout must match the training environment")
    if report.get("initial_yaw_range_deg", 0.0) != env.task.initial_yaw_range_deg:
        raise ValueError("vision demo reset yaw must match the training environment")
    if report.get("robot_xml", LEGACY_XML) != env.task.robot_xml:
        raise ValueError("vision demo robot XML must match the training environment")
    if report.get("placement_rule", LEGACY_PLACEMENT) != env.task.placement_rule:
        raise DemoError("vision demo placement rule must match the training environment")
    expected_dr = env.randomization.ranges if env.randomization is not None else None
    if report.get("visual_dr") != expected_dr:
        raise ValueError("vision demo camera DR must match the training environment")
    has_depth = report["schema_version"] == 2
    has_mask = report["schema_version"] == 3
    if (env.goal_mask and not has_mask) or report.get("goal_mask") != (
        MASK_CONFIG if has_mask else None
    ):
        raise ValueError("incompatible external goal mask contract")
    if report.get("external_depth") != (DEPTH_CONFIG if has_depth else None) or (
        env.external_depth and not has_depth
    ):
        raise ValueError("missing or incompatible external depth in vision demos")
    files = DATA_FILES + (("depth.npy",) if has_depth else ("goal_mask.npy",) if has_mask else ())
    if report["files"] != {name: checksum(path / name) for name in files}:
        raise ValueError("vision demo files do not match their validation report")
    dataset = DemoDataset.load(path / "state.npz")
    dataset.check_frame(env.control_config, env.task.initial_yaw_range_deg)
    if report["successful_placements"] != len(dataset.episodes):
        raise ValueError("vision demo count does not match the validation report")
    rgb = np.load(path / "rgb.npy", mmap_mode="r", allow_pickle=False)
    proprio = np.load(path / "proprio.npy", mmap_mode="r", allow_pickle=False)
    count = sum(len(episode.actions) + 1 for episode in dataset.episodes)
    masks = np.load(path / "goal_mask.npy", mmap_mode="r", allow_pickle=False) if has_mask else None
    if masks is not None and (
        masks.shape != (len(dataset.episodes), *MASK_SHAPE)
        or masks.dtype != np.uint8
        or masks.max() != 1
        or not masks.any(axis=(1, 2, 3)).all()
    ):
        raise ValueError("invalid binary goal masks")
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
    contacts = replay_demo_contacts(dataset, env) if env.critic_finger_contacts else None
    for index, episode in enumerate(dataset.episodes):
        stop = start + len(episode.actions) + 1
        actor = {"rgb": rgb[start:stop], "proprio": proprio[start:stop]}
        if depth is not None:
            actor["depth"] = depth[start:stop]
        # A cache may contain extra sensors. Only the online actor's inputs enter replay.
        if env.goal_mask:
            actor["goal_mask"] = np.broadcast_to(masks[index], (stop - start, *MASK_SHAPE))
        replay = episode.for_replay(env, actor)
        episodes.append(
            replace(replay, finger_contacts=contacts[index]) if contacts is not None else replay
        )
        start = stop
    return tuple(episodes)
