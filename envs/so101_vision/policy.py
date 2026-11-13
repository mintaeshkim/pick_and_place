"""RGB actor used by both RLPD and CPU inference."""

import torch
from torch import nn

from agent.sac import Actor, SACConfig
from envs.so101_vision.observation import CAMERAS, PROPRIO_DIM


class VisionActor(Actor):
    def __init__(self, action_dim: int, config: SACConfig):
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

    def forward(
        self, proprio: torch.Tensor, rgb: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        views = rgb.flatten(0, 1).float().mul_(1 / 255.0)
        features = self.encoder(views).reshape(proprio.shape[0], -1)
        return super().forward(torch.cat((proprio, features), dim=-1))
