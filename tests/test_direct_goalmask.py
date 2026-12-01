"""The reset-time external goal mask works with both visual learning recipes."""

from dataclasses import replace

import numpy as np
import torch

from config import LEGACY_PLACEMENT, RLPDConfig
from rl.policy import ExternalMaskActor, GoalMaskActor, VisionActor
from rl.rlpd import RLPDAgent
from task.env import SO101_TASK, VisualFrameEnv
from task.observations import MASK_SHAPE, PROPRIO_DIM, RGB_SHAPE, resize_goal_mask


def test_mask_tracks_reset_and_camera_dr_not_the_arm_or_cube():
    task = replace(SO101_TASK, placement_rule=LEGACY_PLACEMENT)
    with VisualFrameEnv(task=task, visual_dr=True, goal_mask=True) as env:
        masks = []
        for seed in (10, 11, 10):
            initial, _ = env.reset(seed=seed)
            obs = initial["actor"]
            assert set(obs) == {"rgb", "goal_mask", "proprio"}
            mask = obs["goal_mask"]
            assert mask.shape == MASK_SHAPE and set(np.unique(mask)) == {0, 1}
            native = env.world.external_goal_mask(env.render_sizes["external"])
            np.testing.assert_array_equal(mask, resize_goal_mask(native))
            obs2, *_ = env.step(np.ones(6, np.float32))
            np.testing.assert_array_equal(obs2["actor"]["goal_mask"], mask)
            masks.append(mask.copy())
        assert not np.array_equal(masks[0], masks[1])
        np.testing.assert_array_equal(masks[0], masks[2])


def test_td_only_encoder_without_privileged_state_or_teacher():
    torch.manual_seed(4)
    cfg = RLPDConfig(hidden_dims=(16,), num_critics=2)
    agent = RLPDAgent(40, 6, cfg, actor=GoalMaskActor(6, cfg))
    n = 4
    batch = {
        "reward": -torch.ones(n, 1),
        "action": torch.zeros(n, 6),
        "terminated": torch.zeros(n, 1),
    }
    for prefix in ("", "next_"):
        batch[prefix + "proprio"] = torch.rand(n, PROPRIO_DIM)
        batch[prefix + "rgb"] = torch.randint(256, (n, *RGB_SHAPE), dtype=torch.uint8)
        batch[prefix + "goal_mask"] = torch.randint(2, (n, *MASK_SHAPE), dtype=torch.uint8)
    encoder = agent.actor.encoder

    def parameters(opt):
        return {id(p) for group in opt.param_groups for p in group["params"]}

    assert parameters(agent.actor_optimizer).isdisjoint(parameters(agent.critic_optimizer))
    assert {id(p) for p in encoder.parameters()} <= parameters(agent.critic_optimizer)
    first = encoder.cnn[0].weight.detach().clone()
    head = agent.actor.network[0].weight.detach().clone()
    agent._update_actor(batch)
    assert torch.equal(first, encoder.cnn[0].weight)
    assert not torch.equal(head, agent.actor.network[0].weight)
    result = agent.update(batch)  # There is deliberately no state, next_state, phase or teacher.
    assert np.isfinite(list(result.values())).all()
    assert not torch.equal(first, encoder.cnn[0].weight)
    assert encoder.cnn[0].weight.grad[:, 3].abs().sum() > 0
    target = agent.target_encoder.cnn[0].weight
    torch.testing.assert_close(target, torch.lerp(first, encoder.cnn[0].weight, cfg.tau))
    clone = RLPDAgent(40, 6, cfg, actor=GoalMaskActor(6, cfg))
    clone.load_state_dict(agent.state_dict())
    torch.testing.assert_close(clone.target_encoder.cnn[0].weight, target)
    assert agent.critic_updates == agent.actor_updates == 1


def test_optional_teacher_changes_actor_head_only_with_unit_weight():
    torch.manual_seed(18)
    cfg = RLPDConfig(hidden_dims=(16,), num_critics=2)
    plain, guided = [RLPDAgent(40, 6, cfg, actor=GoalMaskActor(6, cfg)) for _ in range(2)]
    guided.load_state_dict(plain.state_dict())
    batch = {
        "proprio": torch.rand(4, PROPRIO_DIM),
        "rgb": torch.randint(256, (4, *RGB_SHAPE), dtype=torch.uint8),
        "goal_mask": torch.randint(2, (4, *MASK_SHAPE), dtype=torch.uint8),
    }
    labels = torch.full((2, 6), 0.75, requires_grad=True)  # online half only
    with torch.no_grad():
        predicted = guided.actor.deterministic(
            batch["proprio"][:2], batch["rgb"][:2], batch["goal_mask"][:2]
        )
        mse = (predicted - labels).square().mean().item()
    encoder = [p.detach().clone() for p in guided.actor.encoder.parameters()]
    torch.manual_seed(77)
    base = plain._update_actor(batch)
    torch.manual_seed(77)
    result = guided._update_actor(batch, teacher_actions=labels, teacher_weight=1.0)
    np.testing.assert_allclose(result["actor_loss"], base["actor_loss"] + mse, atol=1e-6)
    np.testing.assert_allclose(result["teacher_mse"], mse, atol=1e-6)
    assert "teacher_mse" not in base and labels.grad is None
    assert all(
        torch.equal(old, new)
        for old, new in zip(encoder, guided.actor.encoder.parameters(), strict=True)
    )
    assert any(
        not torch.equal(a, b)
        for a, b in zip(
            plain.actor.network.parameters(), guided.actor.network.parameters(), strict=True
        )
    )


def test_asymmetric_teacher_gradient_reaches_rgb_encoder_and_critic_sees_state():
    torch.manual_seed(13)
    cfg = RLPDConfig(hidden_dims=(32,), num_critics=2)
    base, guided = [RLPDAgent(40, 6, cfg, actor=VisionActor(6, cfg)) for _ in range(2)]
    guided.load_state_dict(base.state_dict())
    assert not guided.visual_td and guided.actor.encoder[0].in_channels == 3
    batch = {
        "state": torch.randn(4, 40),
        "proprio": torch.randn(4, PROPRIO_DIM),
        "rgb": torch.randint(256, (4, *RGB_SHAPE), dtype=torch.uint8),
    }
    labels = torch.full((2, 6), 0.8, requires_grad=True)
    critic_inputs = []
    hook = guided.critic.register_forward_pre_hook(lambda _, args: critic_inputs.append(args[0]))
    torch.manual_seed(7)
    base._update_actor(batch)
    torch.manual_seed(7)
    metrics = guided._update_actor(batch, teacher_actions=labels, teacher_weight=1.0)
    hook.remove()
    assert len(critic_inputs) == 1 and critic_inputs[0] is batch["state"]
    assert metrics["teacher_mse"] > 0 and labels.grad is None
    grad = base.actor.encoder[0].weight.grad
    assert grad.abs().sum() > 0  # SAC alone reaches the RGB encoder.
    assert not torch.allclose(grad, guided.actor.encoder[0].weight.grad)  # Teacher MSE does, too.


def test_asymmetric_mask_starts_like_rgb_changes_only_external_and_learns_from_actor():
    cfg = RLPDConfig(hidden_dims=(32,), num_critics=2)

    def build(actor):
        torch.manual_seed(42)
        return RLPDAgent(40, 6, cfg, actor=actor(6, cfg))

    control, masked = build(VisionActor), build(ExternalMaskActor)
    assert not masked.visual_td and masked.target_encoder is None
    for module in ("actor", "critic"):
        other = getattr(masked, module).state_dict()
        for name, value in getattr(control, module).state_dict().items():
            assert torch.equal(value, other[name])
    kernel = masked.actor.mask_kernel
    assert torch.count_nonzero(kernel) == 0
    batch = {
        "state": torch.randn(4, 40),
        "proprio": torch.randn(4, PROPRIO_DIM),
        "rgb": torch.randint(256, (4, *RGB_SHAPE), dtype=torch.uint8),
        "goal_mask": torch.randint(2, (4, *MASK_SHAPE), dtype=torch.uint8),
    }
    proprio, rgb, mask = (batch[k] for k in ("proprio", "rgb", "goal_mask"))
    with torch.no_grad():
        torch.testing.assert_close(
            masked.actor.deterministic(proprio, rgb, mask),
            control.actor.deterministic(proprio, rgb),
            rtol=0,
            atol=0,
        )
    critic_inputs = []
    hook = masked.critic.register_forward_pre_hook(lambda _, args: critic_inputs.append(args[0]))
    metrics = masked._update_actor(batch, teacher_actions=torch.ones(2, 6), teacher_weight=1.0)
    hook.remove()
    assert critic_inputs[0] is batch["state"] and metrics["teacher_mse"] > 0
    assert kernel.grad.abs().sum() > 0 and masked.actor.encoder[0].weight.grad.abs().sum() > 0
    features = []
    hook = masked.actor.encoder[1].register_forward_pre_hook(
        lambda _, args: features.append(args[0].unflatten(0, (-1, 2)))
    )
    with torch.no_grad():
        for plane in (torch.zeros_like(mask), mask):
            masked.actor(proprio, rgb, plane)
    hook.remove()
    assert torch.equal(features[0][:, 0], features[1][:, 0])  # wrist
    assert not torch.equal(features[0][:, 1], features[1][:, 1])  # external
