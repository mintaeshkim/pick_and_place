"""RGB actor used by both RLPD and CPU inference."""

import json
from dataclasses import fields
from hashlib import file_digest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agent.sac import Actor, SACConfig
from envs.so101_state.config import ControlConfig
from envs.so101_state.contracts import ALL_JOINTS
from envs.so101_vision.observation import (
    CAMERAS,
    DEPTH_CONFIG,
    DEPTH_MAX_MM,
    PROPRIO_DIM,
    RGB_SHAPE,
    VisionObservation,
)
from envs.so101_vision.scene import LEGACY_RENDER_CONFIG


class VisionActor(Actor):
    def __init__(self, action_dim: int, config: SACConfig, *, external_depth: bool = False):
        features = 64
        super().__init__(PROPRIO_DIM + len(CAMERAS) * features, action_dim, config)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=4, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 8)),
            nn.Flatten(),
            nn.Linear(32 * 4 * 8, features),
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
        self, proprio: torch.Tensor, rgb: torch.Tensor, depth: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        views = rgb.flatten(0, 1).float().mul_(1 / 255.0)
        if (depth is None) != (self.depth_kernel is None):
            raise ValueError("external depth input does not match the actor")
        if depth is None:
            features = self.encoder(views)
        else:
            first = self.encoder[0]
            wrist, external = first(views).unflatten(0, (-1, 2)).unbind(dim=1)
            depth_features = F.conv2d(
                depth.float() / DEPTH_MAX_MM,
                self.depth_kernel,
                stride=first.stride,
                padding=first.padding,
            )
            combined = torch.stack((wrist, external + depth_features), dim=1)
            features = self.encoder[1:](combined.flatten(0, 1))
        return super().forward(torch.cat((proprio, features.reshape(proprio.shape[0], -1)), dim=-1))


class VisionJointPolicy:
    """Frozen visual actor with the exact camera, joint, and command contract."""

    def __init__(self, payload, device="cpu"):
        if payload.get("format") != "so101_visual_joint_actor" or payload.get(
            "schema_version"
        ) not in (1, 2):
            raise ValueError("expected an exported SO-101 visual joint actor")
        self.external_depth = payload["schema_version"] == 2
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
        if payload["goal_spec"]["action_dim"] != 6:
            raise ValueError("deployment requires five joint deltas and one gripper target")
        self.metadata = {key: value for key, value in payload.items() if key != "actor"}
        self.metadata.setdefault("render_config", LEGACY_RENDER_CONFIG.copy())
        self.camera_sizes = {
            view: tuple(payload["camera_geometry"][view]["render_size"]) for view in CAMERAS
        }
        if any(len(size) != 2 or min(size) <= 0 for size in self.camera_sizes.values()):
            raise ValueError("camera sizes must contain a positive height and width")
        names = {field.name for field in fields(SACConfig)}
        config = SACConfig(**{k: v for k, v in payload["agent_config"].items() if k in names})
        self.device = torch.device(device)
        self.actor = (
            VisionActor(6, config, external_depth=self.external_depth)
            .to(self.device)
            .eval()
            .requires_grad_(False)
        )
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
            or settings.get("algorithm") != "asymmetric visual GC-RLPD"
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
        return cls(
            {
                "schema_version": 2 if settings.get("external_depth") else 1,
                "external_depth": settings.get("external_depth"),
                "format": "so101_visual_joint_actor",
                "training_step": int(source["step"]),
                "actor": source["agent"]["actor"],
                "agent_config": source["agent_config"],
                "joint_order": list(ALL_JOINTS),
                "source_sha256": digest,
                "render_config": settings.get("render_config", LEGACY_RENDER_CONFIG),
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
        action = self.actor.deterministic(proprio, rgb, depth)[0].cpu().numpy()
        if not np.isfinite(action).all():
            raise ValueError("actor returned a non-finite action")
        return action
