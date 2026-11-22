"""RLPD with demonstration replay and an ensemble of LayerNorm critics."""

from dataclasses import dataclass
from itertools import pairwise
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from agent.sac import Actor, SACAgent, SACConfig

DEFAULT_UTD_RATIO = 1


@dataclass(frozen=True, slots=True)
class RLPDConfig(SACConfig):
    num_critics: int = 10
    target_subset_size: int = 2
    utd_ratio: int = DEFAULT_UTD_RATIO

    def __post_init__(self) -> None:
        if self.num_critics < 2 or not 1 <= self.target_subset_size <= self.num_critics:
            raise ValueError("invalid RLPD critic ensemble or target subset size")
        if self.utd_ratio < 1 or not self.hidden_dims or min(self.hidden_dims) < 1:
            raise ValueError("RLPD needs positive UTD and hidden dimensions")


class EnsembleLayer(nn.Module):
    """Independent linear layers, optionally followed by LayerNorm and ReLU."""

    def __init__(self, count: int, inputs: int, outputs: int, normalize: bool):
        super().__init__()
        bound = 1 / sqrt(inputs)
        self.weight = nn.Parameter(torch.empty(count, inputs, outputs).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(count, 1, outputs).uniform_(-bound, bound))
        self.scale = nn.Parameter(torch.ones(count, 1, outputs)) if normalize else None
        self.offset = nn.Parameter(torch.zeros(count, 1, outputs)) if normalize else None

    def forward(self, value: torch.Tensor, indices: torch.Tensor | None = None) -> torch.Tensor:
        def select(parameter):
            return parameter if indices is None else parameter[indices]

        value = torch.bmm(value, select(self.weight)) + select(self.bias)
        if self.scale is not None:
            value = F.layer_norm(value, (value.shape[-1],))
            value = (value * select(self.scale) + select(self.offset)).relu()
        return value


class EnsembleCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: tuple[int, ...], count: int):
        super().__init__()
        self.count = count
        widths = (state_dim + action_dim, *hidden_dims, 1)
        self.layers = nn.ModuleList(
            EnsembleLayer(count, inputs, outputs, normalize=index < len(widths) - 2)
            for index, (inputs, outputs) in enumerate(pairwise(widths))
        )

    def forward(
        self, state: torch.Tensor, action: torch.Tensor, indices: torch.Tensor | None = None
    ) -> torch.Tensor:
        count = self.count if indices is None else len(indices)
        value = torch.cat((state, action), dim=-1).unsqueeze(0).expand(count, -1, -1)
        for layer in self.layers:
            value = layer(value, indices)
        return value


class RLPDAgent(SACAgent):
    def __init__(
        self,
        state_dim,
        action_dim,
        config: RLPDConfig | None = None,
        device="cpu",
        *,
        actor: Actor | None = None,
    ):
        super().__init__(state_dim, action_dim, config or RLPDConfig(), device, actor=actor)
        self.critic_updates = self.actor_updates = 0

    def _make_critic(self) -> EnsembleCritic:
        return EnsembleCritic(
            self.state_dim, self.action_dim, self.config.hidden_dims, self.config.num_critics
        )

    def _policy_q(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.critic(state, action).mean(dim=0)

    @torch.no_grad()
    def _critic_target(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        action, logp = self.actor.sample(*self._actor_inputs(batch, "next_"))
        indices = torch.randperm(self.config.num_critics, device=self.device)[
            : self.config.target_subset_size
        ]
        next_q = self.target_critic(batch["next_state"], action, indices).min(dim=0).values
        target = batch["reward"] + self.config.gamma * (1 - batch["terminated"]) * (
            next_q - self.alpha.detach() * logp
        )
        return target, logp

    def update(
        self,
        batch: dict[str, torch.Tensor],
        *,
        teacher_actions: torch.Tensor | None = None,
        teacher_weight: float = 0.0,
    ) -> dict[str, float]:
        count = len(batch["state"])
        if count < self.config.utd_ratio or count % self.config.utd_ratio:
            raise ValueError("RLPD batch must contain one full minibatch per critic update")
        size = count // self.config.utd_ratio
        statistics = []
        for start in range(0, count, size):
            part = {key: value[start : start + size] for key, value in batch.items()}
            target, _ = self._critic_target(part)
            values = self.critic(part["state"], part["action"])
            loss = (values - target.unsqueeze(0)).square().mean()
            self.critic_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.critic_optimizer.step()
            self._update_target_critic()
            statistics.append(torch.stack((loss.detach(), values.detach().mean(), target.mean())))
            self.critic_updates += 1
        metrics = self._update_actor(
            part, teacher_actions=teacher_actions, teacher_weight=teacher_weight
        )
        self.actor_updates += 1
        loss, data_q, target_q = torch.stack(statistics).mean(dim=0).tolist()
        return {"critic_loss": loss, "mean_data_q": data_q, "mean_target_q": target_q, **metrics}

    def state_dict(self) -> dict[str, object]:
        return {
            **super().state_dict(),
            "update_counts": {"critic": self.critic_updates, "actor": self.actor_updates},
        }

    def load_state_dict(self, payload: dict[str, object]) -> None:
        super().load_state_dict(payload)
        self.critic_updates = int(payload["update_counts"]["critic"])
        self.actor_updates = int(payload["update_counts"]["actor"])
