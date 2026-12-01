"""One RLPD update: fit the critic ensemble, then the actor and its entropy temperature."""

import copy
from itertools import pairwise
from math import sqrt

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from torch.nn import functional as F

from config import RLPDConfig
from rl.policy import Actor, GoalMaskActor, VisionActor


class RLPDAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: RLPDConfig | None = None,
        device: str | torch.device = "cpu",
        *,
        actor: Actor | None = None,
        critic_rgb_features: bool = False,
        critic_finger_contacts: bool = False,
    ):
        self.config = config or RLPDConfig()
        if self.config.utd_ratio != 1:
            raise ValueError("the final recipe uses UTD 1")
        self.critic_updates = self.actor_updates = 0
        self.state_dim, self.action_dim = state_dim, action_dim
        self.device = torch.device(device)
        self.actor = (actor if actor is not None else Actor(state_dim, action_dim, self.config)).to(
            self.device
        )
        self.visual_td = isinstance(self.actor, GoalMaskActor)
        self.critic_rgb_features = critic_rgb_features
        self.critic_finger_contacts = critic_finger_contacts
        if critic_finger_contacts and not critic_rgb_features:
            raise ValueError("critic finger contacts require detached RGB features")
        critic_dim = self.actor.encoder.output_dim if self.visual_td else state_dim
        if critic_rgb_features:
            if type(self.actor) is not VisionActor or self.actor.depth_kernel is not None:
                raise ValueError("detached critic features require the plain two-view RGB actor")
            critic_dim += self.actor.rgb_feature_dim
        self.critic = EnsembleCritic(
            critic_dim, action_dim, self.config.hidden_dims, self.config.num_critics
        ).to(self.device)
        if critic_finger_contacts:
            # Identical seeded Q at step zero: insert two trainable zeros before action weights.
            first = self.critic.layers[0]
            w = first.weight.detach()
            zeros = w.new_zeros((w.shape[0], 2, w.shape[2]))
            first.weight = nn.Parameter(
                torch.cat((w[:, :critic_dim], zeros, w[:, critic_dim:]), dim=1)
            )
        self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)
        self.target_encoder = (
            copy.deepcopy(self.actor.encoder).requires_grad_(False) if self.visual_td else None
        )
        head = self.actor.network if self.visual_td else self.actor
        self.actor_optimizer = torch.optim.Adam(head.parameters(), lr=self.config.actor_lr)
        critic_parameters = list(self.critic.parameters())
        if self.visual_td:
            critic_parameters.extend(self.actor.encoder.parameters())
        self.critic_optimizer = torch.optim.Adam(critic_parameters, lr=self.config.critic_lr)
        self.log_alpha = torch.tensor(
            np.log(self.config.initial_alpha),
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.config.alpha_lr)
        self.target_entropy = (
            -float(action_dim) if self.config.target_entropy is None else self.config.target_entropy
        )

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def act(
        self,
        state: NDArray,
        deterministic: bool = False,
        *,
        rgb: NDArray | None = None,
        depth: NDArray | None = None,
        goal_mask: NDArray | None = None,
    ) -> NDArray:
        tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        single = tensor.ndim == 1
        inputs = (tensor,)
        if rgb is not None:
            inputs += (torch.as_tensor(rgb, device=self.device),)
        if depth is not None:
            inputs += (torch.as_tensor(depth, device=self.device),)
        if goal_mask is not None:
            inputs += (torch.as_tensor(goal_mask, device=self.device),)
        if single:
            inputs = tuple(value.unsqueeze(0) for value in inputs)
        with torch.no_grad():
            action = (
                self.actor.deterministic(*inputs)
                if deterministic
                else self.actor.sample(*inputs)[0]
            )
        return (action[0] if single else action).cpu().numpy()

    @staticmethod
    def _actor_inputs(batch: dict[str, torch.Tensor], prefix: str = "") -> tuple[torch.Tensor, ...]:
        if prefix + "rgb" in batch:
            return tuple(
                batch[prefix + name]
                for name in ("proprio", "rgb", "depth", "goal_mask")
                if prefix + name in batch
            )
        return (batch[prefix + "state"],)

    def _asymmetric_inputs(self, batch, prefix=""):
        state = batch[prefix + "state"]  # normalized simulator observation and desired goal
        inputs = self._actor_inputs(batch, prefix)
        if not self.critic_rgb_features:
            return state, inputs
        proprio, rgb = inputs
        features = self.actor.view_features(rgb)
        # Reuse one CNN pass. Only the action/teacher path can update the encoder.
        critic_inputs = [state, features.detach()]
        if self.critic_finger_contacts:
            critic_inputs.append(batch[prefix + "finger_contacts"].to(dtype=state.dtype))
        return torch.cat(critic_inputs, -1), (torch.cat((proprio, features), -1),)

    def _update_target_critic(self) -> None:
        with torch.no_grad():
            for target_parameter, parameter in zip(
                self.target_critic.parameters(), self.critic.parameters(), strict=True
            ):
                target_parameter.lerp_(parameter, self.config.tau)
            if self.visual_td:
                for target, online in zip(
                    self.target_encoder.parameters(), self.actor.encoder.parameters(), strict=True
                ):
                    target.lerp_(online, self.config.tau)

    def _update_actor(
        self,
        batch: dict[str, torch.Tensor],
        *,
        teacher_actions: torch.Tensor | None = None,
        teacher_weight: float = 0.0,
        cached_inputs=None,
    ) -> dict[str, float]:
        if self.visual_td:
            with torch.no_grad():  # Neither SAC actor loss nor teacher MSE updates the encoder.
                state = self.actor.encoder(*self._actor_inputs(batch))
            inputs = (state,)
        else:
            state, inputs = (
                cached_inputs if cached_inputs is not None else self._asymmetric_inputs(batch)
            )
        self.critic.requires_grad_(False)
        policy_action, log_probability = self.actor.sample(*inputs)
        policy_q = self.critic(state, policy_action).mean(dim=0)
        actor_loss = (self.alpha.detach() * log_probability - policy_q).mean()
        teacher_metrics = {}
        if teacher_actions is not None:
            # Online transitions are the prefix of each RLPD minibatch.
            online_inputs = tuple(value[: len(teacher_actions)] for value in inputs)
            mean_action = self.actor.deterministic(*online_inputs)
            teacher_mse = (mean_action - teacher_actions.detach()).square().mean()
            teacher_metrics = {"teacher_mse": float(teacher_mse.detach())}
            actor_loss = actor_loss + teacher_weight * teacher_mse
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()
        self.critic.requires_grad_(True)

        alpha_loss = -(self.log_alpha * (log_probability.detach() + self.target_entropy)).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()

        return {
            "actor_loss": float(actor_loss.detach()),
            "alpha_loss": float(alpha_loss.detach()),
            "alpha": float(self.alpha.detach()),
            "mean_q": float(policy_q.detach().mean()),
            "mean_log_probability": float(log_probability.detach().mean()),
            **teacher_metrics,
        }

    @torch.no_grad()
    def _critic_target(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        if self.visual_td:
            inputs = self._actor_inputs(batch, "next_")
            next_state = self.target_encoder(*inputs)
        else:
            next_state, inputs = self._asymmetric_inputs(batch, "next_")
        action, logp = self.actor.sample(*inputs)
        indices = torch.randperm(self.config.num_critics, device=self.device)[
            : self.config.target_subset_size
        ]
        next_q = self.target_critic(next_state, action, indices).min(dim=0).values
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
        """Update critic → target critic → actor → entropy temperature on this minibatch."""
        target, _ = self._critic_target(batch)
        cached_inputs = None
        if self.visual_td:
            state = self.actor.encoder(*self._actor_inputs(batch))
        else:
            cached_inputs = self._asymmetric_inputs(batch)
            state = cached_inputs[0]
        values = self.critic(state, batch["action"])
        loss = (values - target.unsqueeze(0)).square().mean()
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.critic_optimizer.step()
        self._update_target_critic()
        self.critic_updates += 1
        metrics = self._update_actor(
            batch,
            teacher_actions=teacher_actions,
            teacher_weight=teacher_weight,
            cached_inputs=cached_inputs,
        )
        self.actor_updates += 1
        return {
            "critic_loss": loss.item(),
            "mean_data_q": values.detach().mean().item(),
            "mean_target_q": target.mean().item(),
            **metrics,
        }

    def state_dict(self) -> dict[str, object]:
        return {
            "update_counts": {"critic": self.critic_updates, "actor": self.actor_updates},
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            **({"target_encoder": self.target_encoder.state_dict()} if self.visual_td else {}),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
            "log_alpha": self.log_alpha.detach(),
        }

    def load_state_dict(self, payload: dict[str, object]) -> None:
        self.actor.load_state_dict(payload["actor"])
        self.critic.load_state_dict(payload["critic"])
        self.target_critic.load_state_dict(payload["target_critic"])
        if self.visual_td:
            self.target_encoder.load_state_dict(payload["target_encoder"])
        with torch.no_grad():
            self.log_alpha.copy_(payload["log_alpha"])

        self.actor_optimizer.load_state_dict(payload["actor_optimizer"])
        self.critic_optimizer.load_state_dict(payload["critic_optimizer"])
        self.alpha_optimizer.load_state_dict(payload["alpha_optimizer"])
        self.critic_updates = int(payload["update_counts"]["critic"])
        self.actor_updates = int(payload["update_counts"]["actor"])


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
