"""State and camera actors used for learning, evaluation and real-arm inference."""

import json
from dataclasses import fields
from hashlib import file_digest
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from torch.distributions import Independent, Normal, TanhTransform, TransformedDistribution
from torch.nn import functional as F

from config import (
    DEFAULT_SCENE,
    HORIZONTAL_ROLL_OFFSET_DEG,
    LEGACY_RENDER_CONFIG,
    ORDERED_PLACEMENT,
    PHASE_GOAL_SPEC,
    SO101_GOAL_SPEC,
    STATE_PHASES,
    ControlConfig,
    GoalSpec,
    RLPDConfig,
    TaskConfig,
)
from robot.control import ALL_JOINTS
from task.observations import (
    CAMERAS,
    DEPTH_CONFIG,
    DEPTH_MAX_MM,
    MASK_CONFIG,
    PROPRIO_DIM,
    RGB_SHAPE,
    VisionObservation,
)


def mlp(input_dim: int, hidden_dims: tuple[int, ...], output_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for hidden_dim in hidden_dims:
        layers.extend((nn.Linear(input_dim, hidden_dim), nn.ReLU()))
        input_dim = hidden_dim
    layers.append(nn.Linear(input_dim, output_dim))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, config: RLPDConfig):
        super().__init__()
        self.action_dim = action_dim
        self.log_std_min, self.log_std_max = config.log_std_min, config.log_std_max
        self.network = mlp(state_dim, config.hidden_dims, 2 * action_dim)

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.network(state).chunk(2, dim=-1)
        return mean, log_std.clamp(self.log_std_min, self.log_std_max)

    def distribution(self, state: torch.Tensor, *inputs: torch.Tensor) -> TransformedDistribution:
        mean, log_std = self(state, *inputs)
        base = Independent(Normal(mean, log_std.exp()), 1)
        return TransformedDistribution(base, [TanhTransform(cache_size=1)])

    def sample(
        self, state: torch.Tensor, *inputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        distribution = self.distribution(state, *inputs)
        action = distribution.rsample()
        return action, distribution.log_prob(action).unsqueeze(-1)

    def deterministic(self, state: torch.Tensor, *inputs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self(state, *inputs)[0])


class VisionActor(Actor):
    features_per_view = 64
    rgb_feature_dim = len(CAMERAS) * features_per_view

    def __init__(self, action_dim: int, config: RLPDConfig, *, external_depth: bool = False):
        super().__init__(PROPRIO_DIM + self.rgb_feature_dim, action_dim, config)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=4, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 8)),
            nn.Flatten(),
            nn.Linear(32 * 4 * 8, self.features_per_view),
            nn.ReLU(),
        )
        # A fourth input channel for only the external view. Both arms of the
        # experiment start with identical RGB weights and policy outputs.
        self.depth_kernel = (
            nn.Parameter(torch.zeros_like(self.encoder[0].weight[:, :1]))
            if external_depth
            else None
        )

    def forward(
        self,
        proprio: torch.Tensor,
        rgb: torch.Tensor | None = None,
        depth: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if rgb is None:  # Learner already concatenated proprio and both view features.
            return super().forward(proprio)
        if (depth is None) != (self.depth_kernel is None):
            raise ValueError("external depth input does not match the actor")
        plane = depth.float() / DEPTH_MAX_MM if depth is not None else None
        return self._forward_views(proprio, rgb, plane, self.depth_kernel)

    def _forward_views(self, proprio, rgb, external_plane, kernel):
        features = self.view_features(rgb, external_plane, kernel)
        return super().forward(torch.cat((proprio, features), dim=-1))

    def view_features(self, rgb, external_plane=None, kernel=None):
        """Actor CNN output only: wrist then external, without proprio or policy head."""
        views = rgb.flatten(0, 1).float().mul_(1 / 255.0)
        if external_plane is None:
            features = self.encoder(views)
        else:
            first = self.encoder[0]
            wrist, external = first(views).unflatten(0, (-1, 2)).unbind(dim=1)
            # Equivalent to a fourth input channel, identically zero for wrist.
            extra = F.conv2d(external_plane, kernel, stride=first.stride, padding=first.padding)
            combined = torch.stack((wrist, external + extra), dim=1)
            features = self.encoder[1:](combined.flatten(0, 1))
        return features.reshape(len(rgb), self.rgb_feature_dim)


class ExternalMaskActor(VisionActor):
    """The asymmetric RGB actor plus a trainable external-only binary goal channel."""

    def __init__(self, action_dim, config):
        super().__init__(action_dim, config)
        # No RNG draw: shared RGB, actor head and state critic start exactly as in the control.
        self.mask_kernel = nn.Parameter(torch.zeros_like(self.encoder[0].weight[:, :1]))

    def forward(self, proprio, rgb, goal_mask):
        return self._forward_views(proprio, rgb, goal_mask.float(), self.mask_kernel)


class GoalMaskEncoder(nn.Module):
    """One CNN for both cameras. The fourth channel is zero on the wrist, the goal on external."""

    output_dim = PROPRIO_DIM + len(CAMERAS) * 64

    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(4, 16, 5, stride=4, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 8)),
            nn.Flatten(),
            nn.Linear(32 * 4 * 8, 64),
            nn.ReLU(),
        )

    def forward(self, proprio, rgb, goal_mask):
        masks = torch.stack((torch.zeros_like(goal_mask), goal_mask), dim=1)
        images = torch.cat((rgb.float().mul_(1 / 255.0), masks.float()), dim=2)
        features = self.cnn(images.flatten(0, 1)).reshape(len(proprio), -1)
        return torch.cat((proprio, features), dim=-1)


class GoalMaskActor(Actor):
    """Deployment encodes raw images; the learner may pass already encoded features to the head."""

    def __init__(self, action_dim, config):
        super().__init__(GoalMaskEncoder.output_dim, action_dim, config)
        self.encoder = GoalMaskEncoder()

    def forward(self, state, rgb=None, goal_mask=None):
        if rgb is not None:
            if goal_mask is None:
                raise ValueError("this RGB policy needs the external frame-opening mask")
            state = self.encoder(state, rgb, goal_mask)
        return super().forward(state)


def goal_policy_state(observation: dict[str, Any], spec: GoalSpec) -> NDArray:
    state = np.asarray(observation["observation"], dtype=np.float32)
    goal = np.asarray(observation["desired_goal"], dtype=np.float32)
    if state.shape[-1:] != (spec.observation_dim,) or goal.shape != (
        *state.shape[:-1],
        spec.goal_dim,
    ):
        raise ValueError("unexpected goal-environment observation shape")
    return np.concatenate((state, goal), axis=-1, dtype=np.float32)


class RunningNormalizer:
    def __init__(self, dimension: int, epsilon: float = 0.01, clip: float = 5.0):
        self.mean = np.zeros(dimension, dtype=np.float64)
        self.variance = np.ones(dimension, dtype=np.float64)
        self.count = 1e-4
        self.epsilon, self.clip = epsilon, clip

    def update(self, values: NDArray) -> None:
        values = np.asarray(values, dtype=np.float64).reshape(-1, self.mean.size)
        if len(values) == 0:
            return
        batch_mean, batch_variance = values.mean(axis=0), values.var(axis=0)
        delta = batch_mean - self.mean
        total = self.count + len(values)
        second_moment = (
            self.variance * self.count
            + batch_variance * len(values)
            + delta**2 * self.count * len(values) / total
        )
        self.mean += delta * len(values) / total
        self.variance = second_moment / total
        self.count = total

    def normalize(self, values: NDArray) -> NDArray:
        values = (np.asarray(values) - self.mean) / (np.sqrt(self.variance) + self.epsilon)
        return np.clip(values, -self.clip, self.clip).astype(np.float32)

    def normalize_tensor(self, values: torch.Tensor) -> torch.Tensor:
        mean = torch.as_tensor(self.mean, dtype=values.dtype, device=values.device)
        std = torch.as_tensor(np.sqrt(self.variance), dtype=values.dtype, device=values.device)
        return ((values - mean) / (std + self.epsilon)).clamp(-self.clip, self.clip)

    def state_dict(self) -> dict[str, Any]:
        return {"mean": self.mean, "variance": self.variance, "count": self.count}

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        mean, variance = np.asarray(payload["mean"]), np.asarray(payload["variance"])
        if mean.shape != self.mean.shape or variance.shape != self.variance.shape:
            raise ValueError("normalizer dimensions do not match")
        self.mean[:], self.variance[:] = mean, variance
        self.count = float(payload["count"])


class GoalNormalizer:
    def __init__(self, spec: GoalSpec):
        self.spec = spec
        self.observation = RunningNormalizer(spec.observation_dim)
        self.goal = RunningNormalizer(spec.goal_dim)

    def update(self, observations: NDArray, achieved_goals: NDArray, desired_goal: NDArray) -> None:
        self.observation.update(observations)
        self.goal.update(np.vstack((np.asarray(desired_goal), achieved_goals)))

    def state(self, observation: dict[str, Any]) -> NDArray:
        raw = goal_policy_state(observation, self.spec)
        return np.concatenate(
            (
                self.observation.normalize(raw[..., : self.spec.observation_dim]),
                self.goal.normalize(raw[..., self.spec.observation_dim :]),
            ),
            axis=-1,
            dtype=np.float32,
        )

    def normalize_state_tensor(self, state: torch.Tensor) -> torch.Tensor:
        split = self.spec.observation_dim
        return torch.cat(
            (
                self.observation.normalize_tensor(state[..., :split]),
                self.goal.normalize_tensor(state[..., split:]),
            ),
            dim=-1,
        )

    def normalize_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        for key in ("state", "next_state"):
            batch[key] = self.normalize_state_tensor(batch[key])
        return batch

    def state_dict(self) -> dict[str, Any]:
        return {
            "observation": self.observation.state_dict(),
            "goal": self.goal.state_dict(),
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        self.observation.load_state_dict(payload["observation"])
        self.goal.load_state_dict(payload["goal"])


def _saved_actor_config(payload):
    """Accept extra settings recorded by older training runs."""
    names = {field.name for field in fields(RLPDConfig)}
    return RLPDConfig(**{k: v for k, v in payload["agent_config"].items() if k in names})


class GoalJointPolicy:
    def __init__(self, payload):
        if payload.get("format") != "so101_goal_joint_actor" or payload.get("schema_version") != 1:
            raise ValueError("expected an exported SO-101 goal-conditioned joint actor")
        self.metadata = {k: v for k, v in payload.items() if k not in ("actor", "normalizer")}
        self.spec = GoalSpec(**payload["goal_spec"])
        self.task = TaskConfig.from_saved(payload["task_config"])
        phase_order = tuple(payload.get("state_phase_order", ()))
        self.observe_phase = bool(phase_order)
        if phase_order and (
            phase_order != STATE_PHASES or self.task.placement_rule != ORDERED_PLACEMENT
        ):
            raise ValueError("unrecognized state phase observation contract")
        expected = PHASE_GOAL_SPEC if self.observe_phase else SO101_GOAL_SPEC
        self.control = ControlConfig(**payload["control_config"])
        if self.spec.observation_dim != expected.observation_dim or (
            self.spec.goal_dim,
            self.spec.action_dim,
        ) != (3, self.control.action_dim):
            raise ValueError("policy does not match the SO-101 observation/action contract")
        self.command_change_weight = payload.get("reward_config", {}).get(
            "command_change_weight", 0.0
        )
        if (
            payload.get("action_mode", self.control.joint_action_mode)
            != self.control.joint_action_mode
        ):
            raise ValueError("policy action mode does not match its control config")
        config = _saved_actor_config(payload)
        self.actor = Actor(self.spec.state_dim, self.spec.action_dim, config).eval()
        self.actor.load_state_dict(payload["actor"])
        self.normalizer = GoalNormalizer(self.spec)
        self.normalizer.load_state_dict(payload["normalizer"])

    @classmethod
    def load(cls, path: str | Path):
        return cls(torch.load(path, map_location="cpu", weights_only=False))

    @torch.no_grad()
    def action_batch(self, state: torch.Tensor) -> torch.Tensor:
        return self.actor.deterministic(self.normalizer.normalize_state_tensor(state))

    def action(self, observation):
        raw = np.r_[observation["observation"], observation["desired_goal"]]
        if not np.isfinite(raw).all():
            raise ValueError("policy observations and goals must be finite")
        state = self.normalizer.state(observation)
        with torch.inference_mode():
            return self.actor.deterministic(torch.from_numpy(state).unsqueeze(0))[0].numpy()


def export_teacher(checkpoint: Path, output: Path) -> None:
    """Export only the state actor, its frozen normalizer and the environment contract."""
    with checkpoint.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    source = torch.load(checkpoint, map_location="cpu", weights_only=False)
    configuration = json.loads((checkpoint.parent / "run_config.json").read_text())
    action_mode = ControlConfig(**configuration["control_config"]).joint_action_mode
    if source.get("stage") != "online" or configuration.get("action_mode") != action_mode:
        raise ValueError("expected an online SO-101 joint-action goal checkpoint")
    payload = {
        "schema_version": 1,
        "format": "so101_goal_joint_actor",
        "training_step": int(source["step"]),
        "agent_type": source["agent_type"],
        "action_mode": action_mode,
        "scene": configuration.get("scene", DEFAULT_SCENE),
        "actor": source["agent"]["actor"],
        "normalizer": source["normalizer"],
        "agent_config": source["agent_config"],
        "reward_config": configuration.get("reward_config", {"command_change_weight": 0.0}),
        **{
            key: configuration[key]
            for key in ("goal_spec", "control_config", "task_config", "actuator_parameters")
        },
        "source_checkpoint": checkpoint.name,
        "source_sha256": digest,
    }
    if "state_phase_order" in configuration:
        payload["state_phase_order"] = configuration["state_phase_order"]
    if "placement_protocol" in configuration:
        payload["placement_protocol"] = configuration["placement_protocol"]
    GoalJointPolicy(payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        torch.save(payload, f)


class VisionJointPolicy:
    """Frozen visual actor with the exact camera, joint, and command contract."""

    def __init__(self, payload, device="cpu"):
        if payload.get("format") != "so101_visual_joint_actor" or payload.get(
            "schema_version"
        ) not in (1, 2, 3, 4):
            raise ValueError("expected an exported SO-101 visual joint actor")
        self.external_depth = payload["schema_version"] == 2
        self.goal_mask = payload["schema_version"] in (3, 4)
        if payload.get("goal_mask") != (MASK_CONFIG if self.goal_mask else None):
            raise ValueError("unsupported external goal-mask observation contract")
        if payload.get("external_depth") != (DEPTH_CONFIG if self.external_depth else None):
            raise ValueError("unsupported external depth observation contract")
        if (
            tuple(payload["camera_order"]) != CAMERAS
            or tuple(payload["joint_order"]) != ALL_JOINTS
            or tuple(payload["rgb_shape"]) != RGB_SHAPE
            or payload["proprio_dim"] != PROPRIO_DIM
        ):
            raise ValueError("policy observation order or dimensions do not match deployment")
        self.control = ControlConfig(**payload["control_config"])
        if self.control.fps != 25 or payload["action_mode"] != self.control.joint_action_mode:
            raise ValueError("deployment requires 25 Hz command-relative joint actions")
        action_dim = self.control.action_dim
        if payload["goal_spec"]["action_dim"] != action_dim:
            raise ValueError("policy action width does not match its control config")
        if self.control.link_wrist_to_pan and (
            payload["task_config"].get("home_wrist_roll_deg") != HORIZONTAL_ROLL_OFFSET_DEG
        ):
            raise ValueError("linked wrist control requires a horizontal home in the policy")
        self.metadata = {key: value for key, value in payload.items() if key != "actor"}
        self.metadata.setdefault("render_config", LEGACY_RENDER_CONFIG.copy())
        self.camera_sizes = {
            view: tuple(payload["camera_geometry"][view]["render_size"]) for view in CAMERAS
        }
        if any(len(size) != 2 or min(size) <= 0 for size in self.camera_sizes.values()):
            raise ValueError("camera sizes must contain a positive height and width")
        config = _saved_actor_config(payload)
        self.device = torch.device(device)
        if payload["schema_version"] == 4:
            network = ExternalMaskActor(action_dim, config)
        elif self.goal_mask:
            network = GoalMaskActor(action_dim, config)  # historical TD-only encoder
        else:
            network = VisionActor(action_dim, config, external_depth=self.external_depth)
        self.actor = network.to(self.device).eval().requires_grad_(False)
        self.actor.load_state_dict(payload["actor"])
        if not all(torch.isfinite(value).all() for value in self.actor.parameters()):
            raise ValueError("actor weights must be finite")
        self.encode = VisionObservation(self.control)

    @classmethod
    def load(cls, path: str | Path, device="cpu"):
        return cls(torch.load(path, map_location="cpu", weights_only=False), device)

    @classmethod
    def from_checkpoint(cls, path: str | Path, device="cpu"):
        path = Path(path)
        before = path.stat()
        settings = json.loads((path.parent / "run_config.json").read_text())
        source = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        if (
            source.get("schema_version") != 1
            or source.get("stage") != "online"
            or source.get("agent_type") != "RLPDAgent"
            or settings.get("algorithm")
            not in ("asymmetric visual GC-RLPD", "direct visual GC-RLPD")
        ):
            raise ValueError("expected an online visual GC-RLPD checkpoint")
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        after = path.stat()
        if (after.st_ino, after.st_size, after.st_mtime_ns) != (
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
        ):
            raise RuntimeError("checkpoint changed during export; retry after the checkpoint save")
        version = 2 if settings.get("external_depth") else 1
        if settings.get("goal_mask"):
            version = 3 if settings["algorithm"] == "direct visual GC-RLPD" else 4
        return cls(
            {
                "schema_version": version,
                "goal_mask": settings.get("goal_mask"),
                "external_depth": settings.get("external_depth"),
                "format": "so101_visual_joint_actor",
                "training_step": int(source["step"]),
                "actor": source["agent"]["actor"],
                "agent_config": source["agent_config"],
                "joint_order": list(ALL_JOINTS),
                "source_sha256": digest,
                "render_config": settings.get("render_config", LEGACY_RENDER_CONFIG),
                **(
                    {"placement_protocol": settings["placement_protocol"]}
                    if "placement_protocol" in settings
                    else {}
                ),
                "domain_randomization": {
                    key: settings.get(key)
                    for key in ("visual_dr", "dynamics_dr", "actuator_dr", "latency_dr")
                },
                **{
                    key: settings[key]
                    for key in (
                        "scene",
                        "action_mode",
                        "camera_order",
                        "camera_geometry",
                        "rgb_shape",
                        "proprio_dim",
                        "control_config",
                        "task_config",
                        "goal_spec",
                    )
                },
            },
            device,
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            torch.save(
                {
                    **self.metadata,
                    "actor": {k: v.cpu() for k, v in self.actor.state_dict().items()},
                },
                stream,
            )

    def action(self, frames, measured, command_history):
        for view in CAMERAS:
            if frames[view].shape[:2] != self.camera_sizes[view]:
                raise ValueError(f"{view} frame size differs from the training camera")
        return self.action_observation(self.encode(frames, measured, command_history))

    @torch.inference_mode()
    def action_observation(self, observation):
        """Use the environment's already-preprocessed RGB, including sampled visual DR."""
        proprio = torch.as_tensor(observation["proprio"], device=self.device).unsqueeze(0)
        rgb = torch.as_tensor(observation["rgb"], device=self.device).unsqueeze(0)
        depth = observation.get("depth")
        if depth is not None:
            depth = torch.as_tensor(depth, device=self.device).unsqueeze(0)
        if self.goal_mask:
            if "goal_mask" not in observation:
                raise ValueError("missing reset-time external goal mask")
            extra = torch.as_tensor(observation["goal_mask"], device=self.device).unsqueeze(0)
        else:
            extra = depth
        action = self.actor.deterministic(proprio, rgb, extra)[0].cpu().numpy()
        if not np.isfinite(action).all():
            raise ValueError("actor returned a non-finite action")
        return action
