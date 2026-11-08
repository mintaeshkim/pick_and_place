"""SO-101 policy artifact export and deterministic inference."""

from dataclasses import asdict
from pathlib import Path

import torch
from numpy.typing import NDArray

from pick_and_place.sac import Actor, SACAgent, SACConfig
from pick_and_place.so101.config import ControlConfig, TaskConfig
from pick_and_place.so101.contracts import CartesianAction
from pick_and_place.so101.history import HistoryEncoder
from pick_and_place.so101.normalization import PolicyCodec


def export_policy(
    agent: SACAgent,
    path: str | Path,
    codec: PolicyCodec,
    history_length: int = 3,
) -> None:
    if HistoryEncoder(history_length).size != agent.state_dim:
        raise ValueError("history length does not match the actor state dimension")
    payload = {
        "schema_version": 4,
        "state_dim": agent.state_dim,
        "action_dim": agent.action_dim,
        "history_length": history_length,
        "sac_config": asdict(agent.config),
        "task_config": asdict(codec.task),
        "control_config": asdict(codec.control),
        "actor": agent.actor.state_dict(),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


class SACPolicy:
    """CPU-friendly deterministic policy artifact for deployment."""

    def __init__(self, actor: Actor, codec: PolicyCodec, history_length: int, device: torch.device):
        self.actor, self.codec, self.device = actor.eval(), codec, device
        self.history = HistoryEncoder(history_length)
        self.previous_action: NDArray | None = None

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> "SACPolicy":
        device = torch.device(device)
        payload = torch.load(path, map_location=device, weights_only=False)
        if payload.get("schema_version") != 4:
            raise ValueError("policy predates the direct simulator-control contract")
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

    def action(self, raw_state: NDArray) -> CartesianAction:
        normalized_state = self.codec.normalize_observation(raw_state)
        policy_state = (
            self.history.reset(normalized_state)
            if self.previous_action is None
            else self.history.append(normalized_state, self.previous_action)
        )
        self.previous_action = self.normalized_action(policy_state)
        return self.codec.decode_action(self.previous_action)

    def __call__(self, observation: dict[str, NDArray]) -> NDArray:
        return self.action(observation["state"]).as_vector()

    def reset(self) -> None:
        self.previous_action = None
