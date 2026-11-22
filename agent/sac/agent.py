"""Small goal-conditioned Soft Actor-Critic implementation."""

import copy
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from torch.distributions import Independent, Normal, TanhTransform, TransformedDistribution


@dataclass(frozen=True, slots=True)
class SACConfig:
    hidden_dims: tuple[int, ...] = (256, 256)
    gamma: float = 0.98
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    initial_alpha: float = 0.2
    target_entropy: float | None = None
    log_std_min: float = -5.0
    log_std_max: float = 2.0


def mlp(input_dim: int, hidden_dims: tuple[int, ...], output_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for hidden_dim in hidden_dims:
        layers.extend((nn.Linear(input_dim, hidden_dim), nn.ReLU()))
        input_dim = hidden_dim
    layers.append(nn.Linear(input_dim, output_dim))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, config: SACConfig):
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


class TwinCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: tuple[int, ...]):
        super().__init__()
        self.q1 = mlp(state_dim + action_dim, hidden_dims, 1)
        self.q2 = mlp(state_dim + action_dim, hidden_dims, 1)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, ...]:
        value = torch.cat((state, action), dim=-1)
        return self.q1(value), self.q2(value)


class SACAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: SACConfig | None = None,
        device: str | torch.device = "cpu",
        *,
        actor: Actor | None = None,
    ):
        self.config = config or SACConfig()
        self.state_dim, self.action_dim = state_dim, action_dim
        self.device = torch.device(device)
        self.actor = (actor if actor is not None else Actor(state_dim, action_dim, self.config)).to(
            self.device
        )
        self.critic = self._make_critic().to(self.device)
        self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.config.critic_lr)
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

    def _make_critic(self) -> nn.Module:
        return TwinCritic(self.state_dim, self.action_dim, self.config.hidden_dims)

    def _policy_q(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return torch.minimum(*self.critic(state, action))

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
    ) -> NDArray:
        tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        single = tensor.ndim == 1
        inputs = (tensor,)
        if rgb is not None:
            inputs += (torch.as_tensor(rgb, device=self.device),)
        if depth is not None:
            inputs += (torch.as_tensor(depth, device=self.device),)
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
                for name in ("proprio", "rgb", "depth")
                if prefix + name in batch
            )
        return (batch[prefix + "state"],)

    def _update_critic(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        state, action = batch["state"], batch["action"]
        reward, next_state, terminated = (
            batch["reward"],
            batch["next_state"],
            batch["terminated"],
        )
        with torch.no_grad():
            next_action, next_log_probability = self.actor.sample(
                *self._actor_inputs(batch, "next_")
            )
            target_q = torch.minimum(*self.target_critic(next_state, next_action))
            target = reward + self.config.gamma * (1.0 - terminated) * (
                target_q - self.alpha.detach() * next_log_probability
            )

        q1, q2 = self.critic(state, action)
        loss = nn.functional.mse_loss(q1, target) + nn.functional.mse_loss(q2, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.critic_optimizer.step()
        return loss

    def _update_target_critic(self) -> None:
        with torch.no_grad():
            for target_parameter, parameter in zip(
                self.target_critic.parameters(), self.critic.parameters(), strict=True
            ):
                target_parameter.lerp_(parameter, self.config.tau)

    def _update_actor(
        self,
        batch: dict[str, torch.Tensor],
        *,
        teacher_actions: torch.Tensor | None = None,
        teacher_weight: float = 0.0,
    ) -> dict[str, float]:
        state = batch["state"]
        self.critic.requires_grad_(False)
        inputs = self._actor_inputs(batch)
        policy_action, log_probability = self.actor.sample(*inputs)
        policy_q = self._policy_q(state, policy_action)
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

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        critic_loss = self._update_critic(batch)
        metrics = self._update_actor(batch)
        self._update_target_critic()
        return {"critic_loss": float(critic_loss.detach()), **metrics}

    def state_dict(self) -> dict[str, object]:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
            "log_alpha": self.log_alpha.detach(),
        }

    def load_state_dict(self, payload: dict[str, object]) -> None:
        self.actor.load_state_dict(payload["actor"])
        self.critic.load_state_dict(payload["critic"])
        self.target_critic.load_state_dict(payload["target_critic"])
        with torch.no_grad():
            self.log_alpha.copy_(payload["log_alpha"])

        self.actor_optimizer.load_state_dict(payload["actor_optimizer"])
        self.critic_optimizer.load_state_dict(payload["critic_optimizer"])
        self.alpha_optimizer.load_state_dict(payload["alpha_optimizer"])
