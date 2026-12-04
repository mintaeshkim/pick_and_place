from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from config import LEGACY_XML, SYSID_XML, RLPDConfig
from demos.dataset import load_views
from eval import _Recorder, make_eval_env
from rl.loop import sample_goal_batch
from rl.policy import VisionActor, VisionJointPolicy
from rl.replay import GoalEpisode, ReplayBuffer
from rl.rlpd import RLPDAgent
from task.dr import DYNAMICS_DR_RANGES
from task.env import ARCHIVED_TASK, FrameEnv, VisualFrameEnv
from task.observations import (
    CAMERAS,
    DEPTH_MAX_MM,
    DEPTH_SHAPE,
    PROPRIO_DIM,
    RGB_SHAPE,
    resize_depth,
    resize_rgb,
)
from task.world import ORIGINAL_APPEARANCE, build_model


def test_wrist_calibration_only_changes_wrist_pose_and_two_materials():
    old, new = build_model(appearance=ORIGINAL_APPEARANCE), build_model()
    expected = old.mat_rgba.copy()
    for name in ("cube", "goal_frame"):
        expected[old.mat(name).id, :3] *= 0.76
    np.testing.assert_array_equal(new.mat_rgba, expected)
    np.testing.assert_allclose(new.vis.headlight.ambient, [0.7] * 3)
    for field in (
        "cam_fovy",
        "mat_specular",
        "mat_shininess",
        "geom_pos",
        "body_mass",
        "body_inertia",
        "geom_friction",
        "actuator_gainprm",
        "actuator_biasprm",
    ):
        np.testing.assert_array_equal(getattr(new, field), getattr(old, field))
    for field in ("pos", "quat"):
        np.testing.assert_array_equal(
            getattr(new.camera("scene_camera"), field), getattr(old.camera("scene_camera"), field)
        )
        assert not np.allclose(
            getattr(new.camera("wrist_cam"), field), getattr(old.camera("wrist_cam"), field)
        )


@pytest.mark.parametrize("robot_xml", [LEGACY_XML, SYSID_XML])
def test_v5_only_rotates_wrist_and_keeps_v4_reproducible(robot_xml):
    before = build_model(robot_xml=robot_xml, appearance="white-lego-v4")
    after = build_model(robot_xml=robot_xml)
    old = before.camera("wrist_cam")
    np.testing.assert_array_equal(old.pos, [-0.020569, 0.059780, -0.059155])
    np.testing.assert_allclose(
        old.quat, [0.95734593, -0.25716545, -0.12647053, 0.03687702], atol=1e-8
    )
    assert before.ncam == after.ncam
    for field in ("cam_pos", "cam_fovy", "body_pos", "geom_pos", "geom_quat", "mat_rgba"):
        np.testing.assert_array_equal(getattr(after, field), getattr(before, field))
    np.testing.assert_array_equal(
        after.camera("scene_camera").quat, before.camera("scene_camera").quat
    )
    angle = 2 * np.rad2deg(np.arccos(abs(old.quat @ after.camera("wrist_cam").quat)))
    assert angle == pytest.approx(4.335, abs=0.01)


def test_common_render_contract_is_msaa_four_with_shadows_and_lego_appearance():
    with VisualFrameEnv(visual_dr=True, dynamics_dr=True, actuator_dr=True) as env:
        observation, _ = env.reset(seed=1_000_000)
        assert env.render_config == {
            "msaa_samples": 4,
            "shadows": True,
            "appearance": "white-lego-v5",
        }
        for renderer in env.world._renderers.values():
            assert renderer._mjr_context.offSamples == 4
            assert renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]
        assert observation["actor"]["rgb"].shape == RGB_SHAPE


@pytest.mark.parametrize(
    "saved_render",
    (
        None,
        {"msaa_samples": 0, "shadows": True},
        {"msaa_samples": 4, "shadows": True},
        {"msaa_samples": 4, "shadows": True, "appearance": "white-lego-v3"},
        {"msaa_samples": 4, "shadows": True, "appearance": "white-lego-v4"},
    ),
)
def test_vision_demo_loader_rejects_legacy_rendering(tmp_path, saved_render):
    with VisualFrameEnv() as env:
        report = {
            "schema_version": 1,
            "scene": "vision",
            "camera_order": list(CAMERAS),
            "camera_geometry": env.camera_geometry,
            "rgb_shape": list(RGB_SHAPE),
            "proprio_dim": PROPRIO_DIM,
        }
        if saved_render is not None:
            report["render_config"] = saved_render
        with pytest.raises(ValueError, match="rendering and scene appearance"):
            load_views(tmp_path, env, report)


def test_recording_reuses_actor_frames_without_extra_rendering(tmp_path, monkeypatch):
    class Video:
        def __init__(self, *_):
            pass

        def write(self, rgb):
            assert rgb.dtype == np.uint8 and rgb.shape[-1] == 3

        def close(self):
            pass

    monkeypatch.setattr("eval._Video", Video)
    actions = np.random.default_rng(3).uniform(-1, 1, (12, 6)).astype(np.float32)
    with VisualFrameEnv(visual_dr=True, dynamics_dr=True, actuator_dr=True) as env:
        observation, _ = env.reset(seed=1_000_000)
        expected = [(observation, env.world.data.qpos.copy())]
        for action in actions:
            observation, *_ = env.step(action)
            expected.append((observation, env.world.data.qpos.copy()))
        render = env.world.render
        calls = []
        encode = env.encode_actor
        encoded = []

        def capture_actor(*args):
            result = encode(*args)
            encoded.append(result)
            return result

        def counted_render(*args):
            calls.append(args)
            return render(*args)

        monkeypatch.setattr(env.world, "render", counted_render)
        monkeypatch.setattr(env, "encode_actor", capture_actor)
        recorder = _Recorder(env, tmp_path, [1_000_000])
        observation, _ = recorder.reset(seed=1_000_000)
        for step in range(len(actions) + 1):
            assert observation["actor"] is encoded[-1]
            np.testing.assert_array_equal(
                observation["actor"]["proprio"], expected[step][0]["actor"]["proprio"]
            )
            np.testing.assert_array_equal(env.world.data.qpos, expected[step][1])
            if step < len(actions):
                observation, *_ = recorder.step(actions[step])
        recorder.finish_clip()
        assert len(calls) == 2 * (len(actions) + 1)
        assert (tmp_path / "episode_1000000" / "trace.json").is_file()


def test_external_rgb_center_crop_matches_wrist_input_size():
    external = np.zeros((480, 640, 3), dtype=np.uint8)
    external[60:420] = (30, 50, 70)
    wrist = external[60:420].copy()
    np.testing.assert_array_equal(resize_rgb(external), resize_rgb(wrist))


def test_external_depth_crop_units_and_missing_samples():
    metres = np.zeros((480, 640), np.float32)
    metres[60:420] = 0.543
    metres[60:64, 0:4] = np.nan
    metres[60:64, 4:8] = 5.0
    depth = resize_depth(metres)
    assert depth.shape == DEPTH_SHAPE and depth.dtype == np.int16
    assert depth[0, 0, :3].tolist() == [0, DEPTH_MAX_MM, 543]
    assert np.all(depth[0, -1] == 543)


def test_rgb_and_rgbd_share_seeded_images_physics_and_camera_pose():
    options = {"visual_dr": True, "dynamics_dr": True, "actuator_dr": True}
    with VisualFrameEnv(**options) as rgb, VisualFrameEnv(external_depth=True, **options) as rgbd:
        for seed in [42, 43]:
            a, _ = rgb.reset(seed=seed)
            b, _ = rgbd.reset(seed=seed)
            for step in range(2):
                np.testing.assert_allclose(a["actor"]["rgb"], b["actor"]["rgb"], atol=1, rtol=0)
                np.testing.assert_array_equal(a["observation"], b["observation"])
                np.testing.assert_array_equal(rgb.world.data.cam_xmat, rgbd.world.data.cam_xmat)
                np.testing.assert_array_equal(rgb.world.data.cam_xpos, rgbd.world.data.cam_xpos)
                assert set(a["actor"]) == {"rgb", "proprio"}
                assert b["actor"]["depth"].shape == DEPTH_SHAPE
                assert np.ptp(b["actor"]["depth"]) > 100
                action = np.full(6, 0.2, np.float32)
                a, *_ = rgb.step(action)
                b, *_ = rgbd.step(action)


def test_camera_height_dr_and_legacy_evaluation():
    with VisualFrameEnv(visual_dr=True) as env:
        assert env.camera_geometry["external"]["height_m"] == pytest.approx(0.42)
        rng = np.random.default_rng(14)
        heights = []
        for _ in range(300):
            env.randomization.reset(rng)
            heights.append(env.world.model.camera("scene_camera").pos[2])
        assert 0.40 <= min(heights) < 0.401 and 0.439 < max(heights) <= 0.44
    policy = VisionJointPolicy.load(
        Path(__file__).resolve().parents[1] / "data/deployment/visual_actor_800000.pt"
    )
    with make_eval_env(policy) as env:
        assert env.render_config["appearance"] == ORIGINAL_APPEARANCE
        assert env.camera_geometry["external"]["height_m"] == pytest.approx(0.405)
        _, info = env.reset(seed=42)
        assert info["cube_yaw_deg"] == info["frame_yaw_deg"] == 0


@pytest.mark.parametrize(
    ("name", "robot"),
    [("650000_placement95pct", SYSID_XML), ("870000_placement97pct", LEGACY_XML)],
)
def test_published_policies_keep_their_original_seeded_gains(name, robot):
    folder = Path(__file__).resolve().parents[1] / "data/deployment"
    policy = VisionJointPolicy.load(folder / f"visual_actor_{name}.pt")
    saved = policy.metadata["domain_randomization"]["actuator_dr"]
    with make_eval_env(policy) as env:
        assert (
            env.task.robot_xml == robot and env.render_config["appearance"] == ORIGINAL_APPEARANCE
        )
        env.reset(seed=1_000_000)
        assert env.progress is None  # No ordered gates on the published 650k/870k scores.
        rng = np.random.default_rng(np.random.SeedSequence(1_000_000).spawn(4)[2])
        kp = saved["nominal_kp"] * rng.uniform(0.8, 1.2, size=6)
        kd = saved["nominal_kd"] * rng.uniform(0.8, 1.2, size=6)
        np.testing.assert_array_equal(env.world.model.actuator_gainprm[:, 0], kp)
        np.testing.assert_array_equal(-env.world.model.actuator_biasprm[:, 2], kd)


def test_state_and_visual_use_identical_seeded_physics_randomization():
    options = {"dynamics_dr": True, "actuator_dr": True}
    with FrameEnv(**options) as state, VisualFrameEnv(visual_dr=True, **options) as visual:
        assert state.world.renderer is None
        for seed in (42, 43, 42):
            state_obs, _ = state.reset(seed=seed)
            visual_obs, _ = visual.reset(seed=seed)
            np.testing.assert_array_equal(state_obs["observation"], visual_obs["observation"])
            for field in (
                "body_mass",
                "body_inertia",
                "geom_friction",
                "actuator_gainprm",
                "actuator_biasprm",
            ):
                np.testing.assert_array_equal(
                    getattr(state.world.model, field), getattr(visual.world.model, field)
                )
            assert state.world.command_delay_steps == visual.world.command_delay_steps == [1] * 6
            for _ in range(3):
                action = np.full(6, 0.2, dtype=np.float32)
                state_obs, state_reward, *_ = state.step(action)
                visual_obs, visual_reward, *_ = visual.step(action)
                np.testing.assert_array_equal(state_obs["observation"], visual_obs["observation"])
                assert state_reward == visual_reward


def test_visual_dr_changes_rgb_with_reproducible_resets():
    action = np.full(6, 0.2, dtype=np.float32)
    with VisualFrameEnv() as env:
        nominal, _ = env.reset(seed=42)
        for _ in range(3):
            nominal_step, nominal_reward, *_ = env.step(action)

    with VisualFrameEnv(visual_dr=True) as env:
        first, _ = env.reset(seed=42)
        model = env.world.model
        parameters = (
            model.cam_pos,
            model.cam_quat,
            model.cam_fovy,
            *(values for values, _ in env.randomization.lights),
            env.randomization.rgb_gain,
        )
        original_parameters = [values.copy() for values in parameters]
        camera_positions = original_parameters[0]
        assert np.any(first["actor"]["rgb"] != nominal["actor"]["rgb"], axis=(1, 2, 3)).all()
        np.testing.assert_array_equal(first["desired_goal"], nominal["desired_goal"])
        np.testing.assert_array_equal(first["achieved_goal"], nominal["achieved_goal"])
        for _ in range(3):
            randomized_step, randomized_reward, *_ = env.step(action)
        np.testing.assert_array_equal(env.world.model.cam_pos, camera_positions)
        np.testing.assert_array_equal(randomized_step["observation"], nominal_step["observation"])
        assert randomized_reward == nominal_reward
        env.reset(seed=43)
        assert not np.array_equal(env.world.model.cam_pos, camera_positions)
        repeated, _ = env.reset(seed=42)
        for actual, expected in zip(parameters, original_parameters, strict=True):
            np.testing.assert_array_equal(actual, expected)
        # Rendering can round a channel value to an adjacent 8-bit code.
        np.testing.assert_allclose(repeated["actor"]["rgb"], first["actor"]["rgb"], rtol=0, atol=1)


def test_cube_dynamics_dr_keeps_seeded_appearance_and_changes_contact_friction():
    with VisualFrameEnv(visual_dr=True) as env:
        nominal, _ = env.reset(seed=42)
        world = env.world
        mass = world.model.body_mass[world.cube_body]
        inertia = world.model.body_inertia[world.cube_body].copy()
        friction = world.model.geom_friction.copy()

    with VisualFrameEnv(visual_dr=True, dynamics_dr=True) as env:
        first, _ = env.reset(seed=42)
        for key in ("achieved_goal", "desired_goal"):
            np.testing.assert_array_equal(first[key], nominal[key])
        np.testing.assert_array_equal(first["actor"]["rgb"], nominal["actor"]["rgb"])
        world = env.world
        model = world.model
        first_mass = model.body_mass[world.cube_body]
        first_friction = model.geom_friction.copy()
        low, high = DYNAMICS_DR_RANGES["cube_mass_scale"]
        assert low < first_mass / mass < high
        np.testing.assert_allclose(model.body_inertia[world.cube_body], inertia * first_mass / mass)
        np.testing.assert_allclose(model.body_mass[world.frame_body], 0.055)

        env.step(np.zeros(6, np.float32))
        cube_table = {world.table_geom, world.cube_geom}
        contact = next(
            candidate
            for candidate in world.data.contact
            if {candidate.geom1, candidate.geom2} == cube_table
        )
        scale = contact.friction[0] / max(friction[geom, 0] for geom in cube_table)
        assert DYNAMICS_DR_RANGES["contact_friction_scale"][0] < scale < 1.0
        frame_geoms = np.flatnonzero(model.geom_bodyid == world.frame_body)
        geoms = sorted(cube_table | world.gripper_geoms | set(frame_geoms))
        np.testing.assert_allclose(first_friction[geoms], friction[geoms] * scale)

        env.reset(seed=43)
        assert model.body_mass[world.cube_body] != first_mass
        env.reset(seed=42)
        assert model.body_mass[world.cube_body] == first_mass
        np.testing.assert_array_equal(model.geom_friction, first_friction)


def test_actuator_dr_samples_absolute_servo_gains_with_an_independent_seed():
    options = {"task": ARCHIVED_TASK, "visual_dr": True, "dynamics_dr": True}
    with VisualFrameEnv(**options) as env:
        previous, _ = env.reset(seed=42)
        model = env.world.model
        mass = model.body_mass.copy()
        friction = model.geom_friction.copy()
        force_range = model.actuator_forcerange.copy()

    with VisualFrameEnv(**options, actuator_dr=True) as env:
        first, _ = env.reset(seed=42)
        for key in ("achieved_goal", "desired_goal"):
            np.testing.assert_array_equal(first[key], previous[key])
        np.testing.assert_array_equal(first["actor"]["rgb"], previous["actor"]["rgb"])
        world = env.world
        model, data, ids = world.model, world.data, world.actuators
        np.testing.assert_array_equal(model.body_mass, mass)
        np.testing.assert_array_equal(model.geom_friction, friction)
        np.testing.assert_array_equal(model.actuator_forcerange, force_range)

        kp = model.actuator_gainprm[ids, 0].copy()
        kd = -model.actuator_biasprm[ids, 2].copy()
        rng = np.random.default_rng(np.random.SeedSequence(42).spawn(4)[2])
        np.testing.assert_array_equal(kp, rng.uniform([10] * 5 + [20], [25] * 5 + [50]))
        np.testing.assert_array_equal(kd, rng.uniform([0.25] * 5 + [1.5], [2.5] * 5 + [3.5]))
        np.testing.assert_array_equal(model.actuator_biasprm[ids, 1], -kp)
        data.ctrl[ids] += 0.005
        data.qvel[world.dadr] = 0.05
        mujoco.mj_forward(model, data)
        expected = kp * (data.ctrl[ids] - data.actuator_length[ids])
        expected -= kd * data.actuator_velocity[ids]
        np.testing.assert_allclose(data.actuator_force[ids], expected)

        env.reset(seed=43)
        assert not np.array_equal(model.actuator_gainprm[ids, 0], kp)
        env.reset(seed=42)
        np.testing.assert_array_equal(model.actuator_gainprm[ids, 0], kp)
        np.testing.assert_array_equal(model.actuator_biasprm[ids, 2], -kd)


@pytest.mark.parametrize("external_depth", [False, True])
def test_visual_replay_preserves_frame_pairs_and_rlpd_updates_encoder(external_depth):
    rng = np.random.default_rng(2)
    observations = rng.normal(size=(5, 37)).astype(np.float32)
    observations[:, 0] = np.arange(5)
    rgb = rng.integers(0, 128, size=(5, *RGB_SHAPE), dtype=np.uint8)
    rgb[:, 0, 0, 0, 0] = np.arange(5)
    proprio = rng.uniform(-1, 1, size=(5, PROPRIO_DIM)).astype(np.float32)
    actor_obs = {"rgb": rgb, "proprio": proprio}
    if external_depth:
        actor_obs["depth"] = rng.integers(1, DEPTH_MAX_MM, (5, *DEPTH_SHAPE), dtype=np.int16)
    demo = GoalEpisode(
        observations,
        np.zeros((5, 3), np.float32),
        np.zeros(3, np.float32),
        np.zeros((4, 6), np.float32),
        np.array([0, 0, 0, 1], np.float32),
        actor_observations=actor_obs,
    )
    options = {
        "actor_shapes": {k: (v.shape[1:], v.dtype) for k, v in actor_obs.items()},
    }
    replay = ReplayBuffer(37, 3, 6, 4, 4, **options)
    replay.add_episode(demo)
    restored = ReplayBuffer(37, 3, 6, 4, 4, **options)
    restored.load_state_dict(replay.state_dict())
    config = RLPDConfig(hidden_dims=(16,), num_critics=2, utd_ratio=1)
    agent = RLPDAgent(40, 6, config, actor=VisionActor(6, config, external_depth=external_depth))
    batch = sample_goal_batch(restored, replay, 4, agent.device)
    steps = batch["state"][:, 0].long()
    torch.testing.assert_close(batch["rgb"], torch.from_numpy(rgb)[steps])
    torch.testing.assert_close(batch["next_rgb"], torch.from_numpy(rgb)[steps + 1])
    torch.testing.assert_close(batch["proprio"], torch.from_numpy(proprio)[steps])
    torch.testing.assert_close(batch["next_proprio"], torch.from_numpy(proprio)[steps + 1])

    before = agent.actor.encoder[0].weight.detach().clone()
    metrics = agent.update(batch)
    if external_depth:
        depth = torch.from_numpy(actor_obs["depth"])
        torch.testing.assert_close(batch["depth"], depth[steps])
        torch.testing.assert_close(batch["next_depth"], depth[steps + 1])
        assert torch.count_nonzero(agent.actor.depth_kernel) > 0
    assert all(np.isfinite(value) for value in metrics.values())
    assert not torch.equal(before, agent.actor.encoder[0].weight)
    assert agent.critic_updates == 1 and agent.actor_updates == 1
