import mujoco
import numpy as np
import torch

from agent.replay import FutureGoalReplayBuffer, GoalEpisode
from agent.rlpd import RLPDAgent, RLPDConfig
from agent.training import sample_goal_batch
from envs.so101_state.env import SO101GoalEnv
from envs.so101_vision.env import SO101VisionEnv
from envs.so101_vision.observation import PROPRIO_DIM, RGB_SHAPE, resize_rgb
from envs.so101_vision.policy import VisionActor
from envs.so101_vision.randomization import DYNAMICS_DR_RANGES


def test_external_rgb_center_crop_matches_wrist_input_size():
    external = np.zeros((480, 640, 3), dtype=np.uint8)
    external[60:420] = (30, 50, 70)
    wrist = external[60:420].copy()
    np.testing.assert_array_equal(resize_rgb(external), resize_rgb(wrist))


def test_state_and_visual_use_identical_seeded_physics_randomization():
    options = {"dynamics_dr": True, "actuator_dr": True}
    with SO101GoalEnv(**options) as state, SO101VisionEnv(visual_dr=True, **options) as visual:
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
    with SO101VisionEnv() as env:
        nominal, _ = env.reset(seed=42)
        for _ in range(3):
            nominal_step, nominal_reward, *_ = env.step(action)

    with SO101VisionEnv(visual_dr=True) as env:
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
    with SO101VisionEnv(visual_dr=True) as env:
        nominal, _ = env.reset(seed=42)
        world = env.world
        mass = world.model.body_mass[world.cube_body]
        inertia = world.model.body_inertia[world.cube_body].copy()
        friction = world.model.geom_friction.copy()

    with SO101VisionEnv(visual_dr=True, dynamics_dr=True) as env:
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


def test_actuator_dr_rescales_native_servo_gains_with_an_independent_seed():
    options = {"visual_dr": True, "dynamics_dr": True}
    with SO101VisionEnv(**options) as env:
        previous, _ = env.reset(seed=42)
        model = env.world.model
        mass = model.body_mass.copy()
        friction = model.geom_friction.copy()
        force_range = model.actuator_forcerange.copy()

    with SO101VisionEnv(**options, actuator_dr=True) as env:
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
        assert np.all((200 <= kp) & (kp <= 300)) and np.ptp(kp) > 0
        assert np.all((4 <= kd) & (kd <= 6)) and np.ptp(kd) > 0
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


def test_latency_dr_uses_seeded_joint_and_gripper_delays_in_the_command_queue():
    options = {"visual_dr": True, "dynamics_dr": True, "actuator_dr": True}
    fields = ("body_mass", "geom_friction", "actuator_gainprm", "actuator_biasprm")
    with SO101VisionEnv(**options) as env:
        previous, _ = env.reset(seed=5)
        assert env.world.command_delay_steps == [1] * 6
        parameters = {field: getattr(env.world.model, field).copy() for field in fields}

    with SO101VisionEnv(**options, latency_dr=True) as env:
        first, _ = env.reset(seed=5)
        for key in ("achieved_goal", "desired_goal"):
            np.testing.assert_array_equal(first[key], previous[key])
        np.testing.assert_array_equal(first["actor"]["rgb"], previous["actor"]["rgb"])
        world = env.world
        for field, values in parameters.items():
            np.testing.assert_array_equal(getattr(world.model, field), values)

        first_delays = world.command_delay_steps.copy()
        for seed, joint in ((5, 0), (8, 2)):
            env.reset(seed=seed)
            delays = world.command_delay_steps.copy()
            assert delays[:-1] == [joint] * 5
            assert delays[-1] in (0, 1)
            assert [len(queue) for queue in world.command_queues] == delays
            issued = [world.data.ctrl[world.actuators].copy()]
            for step in range(1, 5):
                _, _, _, _, info = env.step(np.full(6, 0.2, np.float32))
                command = np.r_[info["joint_target_deg"], info["gripper_target"]]
                issued.append(world.to_mujoco(command))
                expected = [
                    issued[max(0, step - delay)][index] for index, delay in enumerate(delays)
                ]
                np.testing.assert_allclose(info["actuator_target_rad"], expected)
            assert world.command_delay_steps == delays

        env.reset(seed=5)
        assert world.command_delay_steps == first_delays

    for delay in (2, 3):
        with SO101VisionEnv(**options, latency_dr=True, gripper_delay_steps=delay) as env:
            env.reset(seed=5)
            assert env.world.command_delay_steps == [0] * 5 + [delay]
            assert [len(queue) for queue in env.world.command_queues] == [0] * 5 + [delay]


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
