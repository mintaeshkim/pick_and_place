"""The asymmetric critic may read the actor's two RGB features, never train them."""

import pytest
import torch

import train
from config import RLPDConfig
from rl.policy import VisionActor
from rl.rlpd import RLPDAgent
from task.observations import PROPRIO_DIM, RGB_SHAPE


def test_detached_rgb_critic_current_next_gradients_and_actor_parity():
    cfg = RLPDConfig(hidden_dims=(32,), num_critics=2)

    def make(enabled):
        torch.manual_seed(91)
        return RLPDAgent(40, 6, cfg, actor=VisionActor(6, cfg), critic_rgb_features=enabled)

    control, agent = make(False), make(True)
    batch = {
        "reward": -torch.ones(4, 1),
        "terminated": torch.zeros(4, 1),
        "action": torch.rand(4, 6),
    }
    for prefix in ("", "next_"):
        batch[prefix + "state"] = torch.randn(4, 40)
        batch[prefix + "proprio"] = torch.randn(4, PROPRIO_DIM)
        batch[prefix + "rgb"] = torch.randint(256, (4, *RGB_SHAPE), dtype=torch.uint8)
    with torch.no_grad():
        expected = {}
        for prefix in ("", "next_"):
            features = agent.actor.view_features(batch[prefix + "rgb"])
            assert features.shape == (4, 128)
            expected[prefix] = torch.cat((batch[prefix + "state"], features), -1)
        inputs = batch["proprio"], batch["rgb"]
        baseline_action = control.actor.deterministic(*inputs)
        torch.testing.assert_close(
            agent.actor.deterministic(*inputs), baseline_action, rtol=0, atol=0
        )
        torch.testing.assert_close(
            agent.actor.deterministic(*agent._asymmetric_inputs(batch)[1]),
            baseline_action,
            rtol=0,
            atol=0,
        )

    seen = []

    def check(prefix):
        def hook(_, args):
            assert not args[0].requires_grad
            torch.testing.assert_close(args[0], expected[prefix], rtol=0, atol=0)
            seen.append(prefix)

        return hook

    encoder = list(agent.actor.encoder.parameters())

    def after_td(*_):
        assert all(p.grad is None for p in encoder)
        assert all(
            p is not q
            for group in agent.critic_optimizer.param_groups
            for q in group["params"]
            for p in encoder
        )

    agent.critic.register_forward_pre_hook(check(""))
    agent.target_critic.register_forward_pre_hook(check("next_"))
    agent.critic_optimizer.register_step_post_hook(after_td)
    labels = torch.full((2, 6), 0.8, requires_grad=True)
    metrics = agent.update(batch, teacher_actions=labels, teacher_weight=1.0)
    assert seen == ["next_", "", ""]  # bootstrap, replay action, sampled policy action
    assert metrics["teacher_mse"] > 0 and labels.grad is None
    assert encoder[0].grad.abs().sum() > 0 and agent.target_encoder is None
    clone = make(True)
    clone.load_state_dict(agent.state_dict())
    torch.testing.assert_close(
        clone.actor.deterministic(*inputs), agent.actor.deterministic(*inputs)
    )


@pytest.mark.parametrize("mode", [["state"], ["rgb", "--direct"], ["rgb", "--external-goal-mask"]])
def test_critic_rgb_flag_cannot_change_another_recipe(mode, capsys):
    with pytest.raises(SystemExit):
        train.main([*mode, "--controlled-placement", "--critic-rgb-features"])
    assert "--critic-rgb-features requires plain rgb" in capsys.readouterr().err
