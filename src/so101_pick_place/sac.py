"""Small goal-conditioned Soft Actor-Critic implementation."""

import copy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from torch.distributions import Independent, Normal, TanhTransform, TransformedDistribution

from so101_pick_place.config import ControlConfig, TaskConfig
from so101_pick_place.contracts import JointAction, Observation
from so101_pick_place.history import HistoryEncoder
from so101_pick_place.normalization import PolicyCodec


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

    def sample(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self(state)
        base = Independent(Normal(mean, log_std.exp()), 1)
        distribution = TransformedDistribution(base, [TanhTransform(cache_size=1)])
        action = distribution.rsample()
        return action, distribution.log_prob(action).unsqueeze(-1)

    def deterministic(self, state: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self(state)[0])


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
        state_dim: int = Observation.SIZE,
        action_dim: int = JointAction.SIZE,
        config: SACConfig | None = None,
        device: str | torch.device = "cpu",
    ):
        self.config = config or SACConfig()
        self.state_dim, self.action_dim = state_dim, action_dim
        self.device = torch.device(device)
        self.actor = Actor(state_dim, action_dim, self.config).to(self.device)
        self.critic = TwinCritic(state_dim, action_dim, self.config.hidden_dims).to(self.device)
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

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def act(self, state: NDArray, deterministic: bool = False) -> NDArray:
        tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action = (
                self.actor.deterministic(tensor) if deterministic else self.actor.sample(tensor)[0]
            )
        return action[0].cpu().numpy()

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        state, action = batch["state"], batch["action"]
        reward, next_state, terminated = (
            batch["reward"],
            batch["next_state"],
            batch["terminated"],
        )
        with torch.no_grad():
            next_action, next_log_probability = self.actor.sample(next_state)
            target_q = torch.minimum(*self.target_critic(next_state, next_action))
            target = reward + self.config.gamma * (1.0 - terminated) * (
                target_q - self.alpha.detach() * next_log_probability
            )

        q1, q2 = self.critic(state, action)
        critic_loss = nn.functional.mse_loss(q1, target) + nn.functional.mse_loss(q2, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        self.critic.requires_grad_(False)
        policy_action, log_probability = self.actor.sample(state)
        policy_q = torch.minimum(*self.critic(state, policy_action))
        actor_loss = (self.alpha.detach() * log_probability - policy_q).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()
        self.critic.requires_grad_(True)

        alpha_loss = -(self.log_alpha * (log_probability.detach() + self.target_entropy)).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()

        with torch.no_grad():
            for target_parameter, parameter in zip(
                self.target_critic.parameters(), self.critic.parameters(), strict=True
            ):
                target_parameter.lerp_(parameter, self.config.tau)

        return {
            "critic_loss": float(critic_loss.detach()),
            "actor_loss": float(actor_loss.detach()),
            "alpha_loss": float(alpha_loss.detach()),
            "alpha": float(self.alpha.detach()),
            "mean_q": float(policy_q.detach().mean()),
        }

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
        self.actor_optimizer.load_state_dict(payload["actor_optimizer"])
        self.critic_optimizer.load_state_dict(payload["critic_optimizer"])
        self.alpha_optimizer.load_state_dict(payload["alpha_optimizer"])
        self.log_alpha.data.copy_(payload["log_alpha"])

    def export_policy(self, path: str | Path, codec: PolicyCodec, history_length: int = 3) -> None:
        if HistoryEncoder(history_length).size != self.state_dim:
            raise ValueError("history length does not match the actor state dimension")
        payload = {
            "schema_version": 2,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "history_length": history_length,
            "sac_config": asdict(self.config),
            "task_config": asdict(codec.task),
            "control_config": asdict(codec.control),
            "actor": self.actor.state_dict(),
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)


class SACPolicy:
    """CPU-friendly deterministic policy artifact for later deployment."""

    def __init__(self, actor: Actor, codec: PolicyCodec, history_length: int, device: torch.device):
        self.actor, self.codec, self.device = actor.eval(), codec, device
        self.history = HistoryEncoder(history_length)
        self.previous_action: NDArray | None = None
        self.previous_raw_state: NDArray | None = None

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> "SACPolicy":
        device = torch.device(device)
        payload = torch.load(path, map_location=device, weights_only=False)
        config = SACConfig(**payload["sac_config"])
        actor = Actor(payload["state_dim"], payload["action_dim"], config).to(device)
        actor.load_state_dict(payload["actor"])
        codec = PolicyCodec(
            TaskConfig(**payload["task_config"]), ControlConfig(**payload["control_config"])
        )
        if HistoryEncoder(payload["history_length"]).size != payload["state_dim"]:
            raise ValueError("policy artifact has an inconsistent history dimension")
        return cls(actor, codec, payload["history_length"], device)

    def normalized_action(self, normalized_state: NDArray) -> NDArray:
        state = torch.as_tensor(
            normalized_state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        with torch.no_grad():
            return self.actor.deterministic(state)[0].cpu().numpy()

    def action(self, raw_state: NDArray) -> JointAction:
        normalized_state = self.codec.normalize_observation(raw_state)
        policy_state = (
            self.history.reset(normalized_state)
            if self.previous_action is None
            else self.history.append(normalized_state, self.previous_action)
        )
        self.previous_action = self.normalized_action(policy_state)
        self.previous_raw_state = np.asarray(raw_state, dtype=np.float32).copy()
        return self.codec.decode_action(self.previous_action, raw_state)

    def record_executed(self, info: dict[str, object]) -> None:
        """Replace requested history action with what passed the FK safety shield."""
        if "executed_action_normalized" in info:
            self.previous_action = np.asarray(
                info["executed_action_normalized"], dtype=np.float32
            )
        elif "executed_action" in info and self.previous_raw_state is not None:
            executed = JointAction.from_array(np.asarray(info["executed_action"]))
            self.previous_action = self.codec.encode_action(executed, self.previous_raw_state)

    def __call__(self, observation: dict[str, NDArray]) -> NDArray:
        return self.action(observation["state"]).as_vector()

    def reset(self) -> None:
        self.previous_action = None
        self.previous_raw_state = None
