"""Privileged contacts must label the same state as the image, never the actor or teacher."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from config import RLPDConfig
from rl.loop import _Rollout
from rl.policy import VisionActor
from rl.replay import ReplayBuffer
from rl.rlpd import RLPDAgent
from task.env import VisualFrameEnv
from task.observations import PROPRIO_DIM, RGB_SHAPE
from task.world import World


def test_contacts_only_include_active_cube_finger_pairs():
    def contact(a, b, dist=0, address=0):
        return SimpleNamespace(geom1=a, geom2=b, dist=dist, efc_address=address)

    # 1=cube; 2=fixed; 3=moving; 4=frame; 5=housing.
    contacts = [contact(2, 4), contact(1, 5), contact(1, 2, 0.001), contact(3, 1, address=-1)]
    world = SimpleNamespace(
        cube_geom=1, finger_geoms=({2}, {3}), data=SimpleNamespace(contact=contacts, ncon=4)
    )

    def read():
        world.data.ncon = len(contacts)
        return World.cube_finger_contacts.fget(world).tolist()

    assert read() == [0, 0]
    contacts.append(contact(1, 3))
    assert read() == [0, 1]
    contacts.append(contact(2, 1))
    assert read() == [1, 1]
    contacts.pop(-2)
    assert read() == [1, 0]


def test_contacts_have_a_separate_observation_space():
    with VisualFrameEnv(critic_finger_contacts=True) as env:
        obs, _ = env.reset(seed=10)
        assert set(obs["actor"]) == {"rgb", "proprio"}
        assert env.observation_space.contains(obs) and obs["observation"].shape == (37,)
        assert obs["finger_contacts"].tolist() == [0, 0]


@pytest.mark.parametrize("storage", [None, "cuda" if torch.cuda.is_available() else "cpu"])
def test_replay_contact_pairs_across_reset_and_checkpoint(storage):
    def make():
        return ReplayBuffer(
            1,
            1,
            1,
            3,
            6,
            seed=3,
            actor_shapes={"proprio": ((1,), np.float32)},
            storage_device=storage,
            critic_finger_contacts=True,
        )

    def obs(i):
        v = np.array([i], np.float32)
        return {
            "observation": v,
            "achieved_goal": v,
            "desired_goal": v * 0,
            "actor": {"proprio": v},
            "finger_contacts": np.array([i % 2, (i // 2) % 2], np.uint8),
        }

    replay = make()
    for i in (0, 5):
        rollout = _Rollout(i, obs(i))
        for j in range(1, 4):
            rollout.append(obs(i + j), np.array([0], np.float32), -1.0, j == 3, {})
        replay.add_episode(rollout.episode())
    saved = replay.state_dict()
    assert set(saved["actor_observations"][0]) == {"proprio"}
    clone = make()
    clone.load_state_dict(saved)
    for buffer in (replay, clone):
        batch = buffer.sample(80, torch.device("cpu"))
        assert set(batch["state"][:, 0].int().tolist()) == {0, 1, 2, 5, 6, 7}
        for prefix in ("", "next_"):
            steps = batch[prefix + "state"][:, 0].int()
            torch.testing.assert_close(
                batch[prefix + "finger_contacts"],
                torch.stack((steps % 2, (steps // 2) % 2), 1).byte(),
            )
        torch.testing.assert_close(batch["next_state"][:, 0], batch["state"][:, 0] + 1)
    del saved["finger_contacts"]
    with pytest.raises(ValueError, match="finger-contact mode"):
        clone.load_state_dict(saved)


def test_only_q_sees_the_two_bits_and_their_weights_learn():
    cfg = RLPDConfig(hidden_dims=(32,), num_critics=2)

    def make(contacts):
        torch.manual_seed(13)
        return RLPDAgent(
            40,
            6,
            cfg,
            actor=VisionActor(6, cfg),
            critic_rgb_features=True,
            critic_finger_contacts=contacts,
        )

    control, candidate = make(False), make(True)
    batch = {
        "action": torch.rand(4, 6),
        "reward": -torch.ones(4, 1),
        "terminated": torch.zeros(4, 1),
    }
    for p in ("", "next_"):
        batch[p + "state"] = torch.randn(4, 40)
        batch[p + "rgb"] = torch.randint(256, (4, *RGB_SHAPE), dtype=torch.uint8)
        batch[p + "proprio"] = torch.randn(4, PROPRIO_DIM)
        bits = torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=torch.uint8)
        batch[p + "finger_contacts"] = bits.flip(0) if p else bits
        q0, a0 = control._asymmetric_inputs(batch, p)
        q1, a1 = candidate._asymmetric_inputs(batch, p)
        torch.testing.assert_close(q1[:, :-2], q0, rtol=0, atol=0)
        torch.testing.assert_close(q1[:, -2:], batch[p + "finger_contacts"].float())
        torch.testing.assert_close(
            candidate.actor.deterministic(*a1), control.actor.deterministic(*a0), rtol=0, atol=0
        )
        torch.testing.assert_close(
            candidate.critic(q1, batch["action"]), control.critic(q0, batch["action"])
        )
        assert not q1.requires_grad and a1[0].requires_grad
    seen = []

    def check(p):
        def hook(_, args):
            torch.testing.assert_close(args[0][:, -2:], batch[p + "finger_contacts"].float())
            seen.append(p)

        return hook

    candidate.critic.register_forward_pre_hook(check(""))
    candidate.target_critic.register_forward_pre_hook(check("next_"))
    weights = candidate.critic.layers[0].weight
    assert not weights[:, 168:170].any()
    candidate.update(batch, teacher_actions=torch.zeros(2, 6), teacher_weight=1.0)
    assert seen == ["next_", "", ""]
    assert weights[:, 168:170].abs().sum(dim=(0, 2)).gt(0).all()
