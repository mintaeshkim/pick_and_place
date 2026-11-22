from dataclasses import replace

import cv2
import mujoco
import numpy as np
import pytest

from envs.so101_state.env import SO101_CONTROL, SO101GoalEnv
from envs.so101_vision.scene import RENDER_SIZES, make_scene, render_views


def test_frame_has_an_open_center_and_cube_starts_outside() -> None:
    env = SO101GoalEnv()
    world = env.world
    walls = np.flatnonzero(
        (world.model.geom_bodyid == world.frame_body) & (world.model.geom_contype != 0)
    )
    assert len(walls) == 4
    sizes = world.model.geom_size[walls]
    np.testing.assert_allclose(2 * np.min(sizes[:, :2], axis=1), 0.016)
    np.testing.assert_allclose(2 * sizes[:, 2], 0.019)
    yaws = []
    try:
        for seed in range(50):
            _, info = env.reset(seed=seed)
            cube, goal = info["cube_position_true_m"], info["goal_xyz_m"]
            assert cube[2] == goal[2] == 0.015
            frame_axes = world.data.xmat[world.frame_body].reshape(3, 3)
            cube_axes = world.data.geom_xmat[world.cube_geom].reshape(3, 3)
            angles = [
                np.rad2deg(np.arctan2(axes[1, 0], axes[0, 0])) for axes in (cube_axes, frame_axes)
            ]
            np.testing.assert_allclose(angles, [info["cube_yaw_deg"], info["frame_yaw_deg"]])
            yaws.append(angles)
            center = world.data.xpos[world.frame_body]
            assert np.any(np.abs(((cube - center) @ frame_axes)[:2]) > 0.0555)
            cube_rect = (tuple(cube[:2]), (0.030, 0.030), angles[0])
            frame_rect = (tuple(goal[:2]), (0.111, 0.111), angles[1])
            assert cv2.rotatedRectangleIntersection(cube_rect, frame_rect)[0] == cv2.INTERSECT_NONE
            assert world.cube_contacts.isdisjoint(walls)
            positions = (world.data.geom_xpos[walls] - center) @ frame_axes
            np.testing.assert_allclose(
                np.min(positions - sizes, axis=0), [-0.0555, -0.0555, 0], atol=1e-12
            )
            np.testing.assert_allclose(np.max(positions + sizes, axis=0), [0.0555, 0.0555, 0.019])
            np.testing.assert_allclose(
                np.abs(positions[:, :2]).max(axis=1)
                - sizes[np.arange(4), np.argmax(np.abs(positions[:, :2]), axis=1)],
                0.0395,
            )
        yaws = np.asarray(yaws)
        assert np.all(np.abs(yaws) <= 5)
        assert np.all(yaws.min(axis=0) < -4) and np.all(yaws.max(axis=0) > 4)
        assert np.any(yaws[:, 0] * yaws[:, 1] < 0)
        with pytest.raises(ValueError, match="outside|clear"):
            env.reset(options={"cube_xy_m": [0.30, 0], "goal_xyz_m": [0.24, 0, 0.015]})
        with pytest.raises(ValueError, match="on the table"):
            env.reset(options={"cube_xy_m": [0.24, 0.10], "goal_xyz_m": [0.24, 0, 0.08]})
    finally:
        env.close()


def test_cube_footprint_uses_the_rotated_physical_opening() -> None:
    with SO101GoalEnv() as env:
        env.reset(seed=8)
        world = env.world
        world.reset(env.goal_xyz, env.goal_xyz, cube_yaw_deg=5, frame_yaw_deg=5)
        frame_axes = world.data.xmat[world.frame_body].reshape(3, 3)
        cube_xy = world.data.qpos[world.cube_qadr : world.cube_qadr + 2]
        # A near-corner placement fits when expressed in the frame's axes.
        cube_xy[:] = env.goal_xyz[:2] + frame_axes[:2, :2] @ [0.0239, 0.0239]
        mujoco.mj_forward(world.model, world.data)
        assert env._observation()[1]["cube_inside_frame"]
        # Inside the old axis-aligned bounds, but one corner crosses the rotated wall.
        cube_xy[:] = env.goal_xyz[:2] + [0.0232, 0.0232]
        mujoco.mj_forward(world.model, world.data)
        assert not env._observation()[1]["cube_inside_frame"]


@pytest.mark.parametrize("picked", [False, True])
def test_settled_cube_in_frame_terminates_only_after_lift(picked) -> None:
    with SO101GoalEnv() as env:
        env.reset(options={"cube_xy_m": [0.24, 0.10], "goal_xyz_m": [0.24, 0, 0.015]})
        world = env.world
        cube_position = world.data.qpos[world.cube_qadr : world.cube_qadr + 3]
        env.picked = picked
        cube_position[:] = env.goal_xyz + [0, 0.045, 0]
        mujoco.mj_forward(world.model, world.data)
        assert any(
            world.model.geom_bodyid[geom] == world.frame_body for geom in world.cube_contacts
        )
        assert not env._observation()[1]["is_success"]

        cube_position[:] = env.goal_xyz
        world.data.qvel[world.cube_dadr : world.cube_dadr + 6] = 0
        mujoco.mj_forward(world.model, world.data)
        _, reward, terminated, truncated, info = env.step(np.array([0, 0, 0, 0, 0, -0.4]))
        assert info["cube_inside_frame"] and info["cube_on_table"]
        assert not info["cube_gripper_contact"]
        assert info["is_success"] == terminated == picked
        assert not truncated
        assert reward == (0.0 if picked else -1.0)


def test_environment_reset_and_step_use_cube_state() -> None:
    with SO101GoalEnv() as env:
        table = env.world.model.geom("table")
        np.testing.assert_allclose(
            [table.pos[0] - table.size[0], table.pos[0] + table.size[0]],
            [-0.024, 0.876],
        )
        assert env.world.renderer is None
        observation, info = env.reset(seed=7)
        assert observation["observation"].shape == (37,)
        np.testing.assert_allclose(observation["achieved_goal"], info["cube_position_true_m"])

        observation, reward, terminated, truncated, info = env.step(
            np.array([0, 0, 0, 0, 0, -0.4], dtype=np.float32)
        )
        np.testing.assert_allclose(observation["achieved_goal"], info["cube_position_true_m"])
        assert reward == -1
        assert not (terminated or truncated)
        np.testing.assert_allclose(info["joint_target_deg"], info["measured_joint_deg"])


def test_seed_reproduces_cube_and_goal() -> None:
    env = SO101GoalEnv()
    _, first = env.reset(seed=11)
    _, second = env.reset(seed=11)

    np.testing.assert_allclose(first["cube_position_true_m"], second["cube_position_true_m"])
    np.testing.assert_allclose(first["goal_xyz_m"], second["goal_xyz_m"])
    assert (first["cube_yaw_deg"], first["frame_yaw_deg"]) == (
        second["cube_yaw_deg"],
        second["frame_yaw_deg"],
    )
    env.close()


def test_vision_scene_renders_both_rgb_views() -> None:
    with make_scene() as env:
        env.reset(seed=3)
        model = env.world.model
        assert model.camera("wrist_cam").fovy.item() == 73.5
        assert model.camera("scene_camera").fovy.item() == 43.2
        assert model.camera("scene_camera").pos[2] == pytest.approx(0.42)
        assert env.world.frame_body is not None
        views = render_views(env, RENDER_SIZES)
        assert views.keys() == {"wrist", "external"}
        for name, rgb in views.items():
            assert rgb.shape == (*RENDER_SIZES[name], 3)
            assert rgb.dtype == np.uint8


def test_lego_details_preserve_mass_and_do_not_participate_in_contact(monkeypatch) -> None:
    from envs.so101_state import simulation

    decorated = simulation.build_model(with_frame=True)
    monkeypatch.setattr(simulation, "add_cube_details", lambda *_: None)
    monkeypatch.setattr(simulation, "add_frame_details", lambda *_: None)
    plain = simulation.build_model(with_frame=True)
    np.testing.assert_array_equal(decorated.body_mass, plain.body_mass)
    np.testing.assert_array_equal(decorated.body_inertia, plain.body_inertia)
    assert decorated.body("cube").mass.item() == pytest.approx(0.014)
    assert decorated.body("goal_frame").mass.item() == pytest.approx(0.055)
    for label, count, top in (("cube", 16, 0.015), ("frame", 96, 0.019)):
        studs = [
            i
            for i in range(decorated.ngeom)
            if decorated.geom(i).name.startswith(f"decor_{label}_stud_")
        ]
        assert len(studs) == count
        assert np.all(decorated.geom_pos[studs, 2] > top)
        np.testing.assert_array_equal(decorated.geom_quat[studs], np.tile([1, 0, 0, 0], (count, 1)))
    for geom in range(decorated.ngeom):
        if decorated.geom(geom).name.startswith("decor_"):
            assert decorated.geom_contype[geom] == decorated.geom_conaffinity[geom] == 0


def test_simulator_applies_measured_command_latency() -> None:
    control = replace(SO101_CONTROL, joint_command_latency_s=(2 / SO101_CONTROL.fps,) * 5)
    env = SO101GoalEnv(control=control)
    env.reset(seed=1)
    initial_goal = env.world.data.ctrl[env.world.actuators].copy()
    action = np.array([1, 0, 0, 0, 0, -0.4], dtype=np.float32)

    env.step(action)
    np.testing.assert_allclose(env.world.data.ctrl[env.world.actuators], initial_goal)
    env.step(action)
    np.testing.assert_allclose(env.world.data.ctrl[env.world.actuators], initial_goal)
    env.step(action)
    assert env.world.data.ctrl[env.world.actuators][0] != initial_goal[0]
    env.close()


def test_native_position_actuator_tracks_a_slow_ramp_without_reversing() -> None:
    env = SO101GoalEnv()
    env.reset(seed=0)
    world = env.world
    initial = world.data.ctrl[world.actuators].copy()
    velocities = []
    for step in range(40):
        world.data.ctrl[world.actuators] = initial
        world.data.ctrl[world.actuators[0]] += np.deg2rad(0.1 * (step + 1))
        for _ in range(world.substeps):
            mujoco.mj_step(world.model, world.data)
            velocities.append(np.rad2deg(world.data.qvel[world.dadr[0]]))
    settled = np.asarray(velocities)[10 * world.substeps :]
    assert np.min(settled) > 0.0
    assert np.std(settled) < 1.0
    env.close()
