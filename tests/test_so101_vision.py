import numpy as np
import torch

from agent.replay import FutureGoalReplayBuffer, GoalEpisode
from agent.rlpd import RLPDAgent, RLPDConfig
from agent.training import sample_goal_batch
from envs.so101_vision.observation import PROPRIO_DIM, RGB_SHAPE
from envs.so101_vision.policy import VisionActor


def test_visual_replay_preserves_frame_pairs_and_rlpd_updates_encoder():
    rng = np.random.default_rng(2)
    observations = rng.normal(size=(5, 37)).astype(np.float32)
    observations[:, 0] = np.arange(5)
    rgb = rng.integers(0, 128, size=(5, *RGB_SHAPE), dtype=np.uint8)
    rgb[:, 0, 0, 0, 0] = np.arange(5)
    proprio = rng.uniform(-1, 1, size=(5, PROPRIO_DIM)).astype(np.float32)
    demo = GoalEpisode(
        observations,
        np.zeros((5, 3), np.float32),
        np.zeros(3, np.float32),
        np.zeros((4, 6), np.float32),
        np.array([0, 0, 0, 1], np.float32),
        actor_observations={"rgb": rgb, "proprio": proprio},
    )
    options = {
        "future_k": 0,
        "terminal_success": True,
        "actor_shapes": {
            "rgb": (RGB_SHAPE, np.dtype(np.uint8)),
            "proprio": ((PROPRIO_DIM,), np.dtype(np.float32)),
        },
    }
    replay = FutureGoalReplayBuffer(37, 3, 6, 4, 4, **options)
    replay.add_episode(demo)
    restored = FutureGoalReplayBuffer(37, 3, 6, 4, 4, **options)
    restored.load_state_dict(replay.state_dict())
    config = RLPDConfig(hidden_dims=(16,), num_critics=2, utd_ratio=4)
    agent = RLPDAgent(40, 6, config, actor=VisionActor(6, config))
    batch = sample_goal_batch(restored, replay, 4, 0.5, config.utd_ratio, agent.device)
    steps = batch["state"][:, 0].long()
    torch.testing.assert_close(batch["rgb"], torch.from_numpy(rgb)[steps])
    torch.testing.assert_close(batch["next_rgb"], torch.from_numpy(rgb)[steps + 1])
    torch.testing.assert_close(batch["proprio"], torch.from_numpy(proprio)[steps])
    torch.testing.assert_close(batch["next_proprio"], torch.from_numpy(proprio)[steps + 1])

    before = agent.actor.encoder[0].weight.detach().clone()
    metrics = agent.update(batch)
    assert all(np.isfinite(value) for value in metrics.values())
    assert not torch.equal(before, agent.actor.encoder[0].weight)
    assert agent.critic_updates == 4 and agent.actor_updates == 1
