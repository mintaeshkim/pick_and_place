import math

import numpy as np
import torch

from agent.sac import SACAgent, SACConfig


def test_sac_update_and_checkpoint_round_trip() -> None:
    torch.manual_seed(0)
    config = SACConfig(hidden_dims=(32, 32))
    agent = SACAgent(state_dim=28, action_dim=4, config=config)
    state = torch.randn(32, 28)
    batch = {
        "state": state,
        "action": torch.rand(32, 4) * 2 - 1,
        "reward": -torch.ones(32, 1),
        "next_state": torch.randn(32, 28),
        "terminated": torch.zeros(32, 1),
    }
    before = agent.act(state[0].numpy(), deterministic=True)
    metrics = agent.update(batch)
    after = agent.act(state[0].numpy(), deterministic=True)
    assert all(math.isfinite(value) for value in metrics.values())
    assert not np.array_equal(before, after)

    restored = SACAgent(state_dim=28, action_dim=4, config=config)
    restored.load_state_dict(agent.state_dict())
    np.testing.assert_array_equal(restored.act(state[0].numpy(), deterministic=True), after)
