from dataclasses import replace

import cv2
import mujoco
import numpy as np
import pytest

from config import LEGACY_PLACEMENT, ORDERED_PLACEMENT, TaskConfig
from task.env import ARCHIVED_TASK, SO101_CONTROL, SO101_TASK, FrameEnv, frame_side
from task.world import RENDER_SIZES


def test_camera_up_home_only_changes_roll_and_initial_command():
    task = replace(ARCHIVED_TASK, exclude_far_starts=True)
    assert TaskConfig.from_saved({}).home_wrist_roll_deg == 0
    with FrameEnv(task=task) as old, FrameEnv(task=replace(task, home_wrist_roll_deg=-90)) as new:
        a, _ = old.reset(seed=60000)
        b, _ = new.reset(seed=60000)
        for key in ("achieved_goal", "desired_goal"):
            np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_array_equal(old.initial_yaws_deg, new.initial_yaws_deg)
        np.testing.assert_allclose(
            new.world.joint_state() - old.world.joint_state(), [0, 0, 0, 0, -90, 0], atol=1e-8
        )
        np.testing.assert_allclose(new.encoder.command_history[:, 4], -90)


def test_three_side_resets_only_replace_far_cubes():
    task = replace(ARCHIVED_TASK, exclude_far_starts=True)
    assert not TaskConfig.from_saved(
        {}
    ).exclude_far_starts  # Re-evaluate old checkpoints as trained.
    seen = set()
    with FrameEnv(task=ARCHIVED_TASK) as old, FrameEnv(task=task) as new:
        for seed in [*range(200), *range(1_000_000, 1_000_100)]:
            _, a = old.reset(seed=seed)
            _, b = new.reset(seed=seed)
            goal = a["goal_xyz_m"]
            np.testing.assert_array_equal(goal, b["goal_xyz_m"])
            np.testing.assert_array_equal(old.initial_yaws_deg, new.initial_yaws_deg)
            cube, selected = a["cube_position_true_m"], b["cube_position_true_m"]
            side = frame_side(cube, goal)
            seen.add(side)
            assert frame_side(selected, goal) != "far"
            if side == "far":
                with pytest.raises(ValueError, match="beyond the frame"):
                    new.reset(seed=seed, options={"cube_xy_m": cube[:2], "goal_xyz_m": goal})
            else:
                np.testing.assert_array_equal(cube, selected)
    assert seen == {"base", "far", "+y", "-y"}


def test_frame_has_an_open_center_and_cube_starts_outside() -> None:
    env = FrameEnv()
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
        assert yaws[:, 0].min() < -4 and yaws[:, 0].max() > 4
        np.testing.assert_array_equal(yaws[:, 1], 0)
        with pytest.raises(ValueError, match="outside|clear"):
            env.reset(options={"cube_xy_m": [0.30, 0], "goal_xyz_m": [0.24, 0, 0.015]})
        with pytest.raises(ValueError, match="on the table"):
            env.reset(options={"cube_xy_m": [0.24, 0.10], "goal_xyz_m": [0.24, 0, 0.08]})
    finally:
        env.close()


def test_cube_footprint_uses_the_rotated_physical_opening() -> None:
    with FrameEnv() as env:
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
@pytest.mark.parametrize("rule", [LEGACY_PLACEMENT, ORDERED_PLACEMENT])
def test_settled_cube_in_frame_terminates_only_after_lift(picked, rule) -> None:
    with FrameEnv(task=replace(SO101_TASK, placement_rule=rule)) as env:
        env.reset(options={"cube_xy_m": [0.24, 0.10], "goal_xyz_m": env.task.goal_xyz_low_m})
        world = env.world
        cube_position = world.data.qpos[world.cube_qadr : world.cube_qadr + 3]
        env.picked = picked
        if env.progress and picked:
            env.progress.phase, env.progress.lifted_at = "carry_place", 1
            env.progress.carried = True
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
    with FrameEnv() as env:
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
    env = FrameEnv()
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
    with FrameEnv(render_mode="rgb_array", image_size=RENDER_SIZES["external"]) as env:
        env.reset(seed=3)
        model = env.world.model
        assert model.camera("wrist_cam").fovy.item() == 73.5
        assert model.camera("scene_camera").fovy.item() == 43.2
        assert model.camera("scene_camera").pos[2] == pytest.approx(0.42)
        assert env.world.frame_body is not None
        views = env.world.render_views(RENDER_SIZES)
        assert views.keys() == {"wrist", "external"}
        for name, rgb in views.items():
            assert rgb.shape == (*RENDER_SIZES[name], 3)
            assert rgb.dtype == np.uint8


def test_lego_details_preserve_mass_and_do_not_participate_in_contact(monkeypatch) -> None:
    from task import world as simulation

    decorated = simulation.build_model()
    monkeypatch.setattr(simulation, "add_cube_details", lambda *_: None)
    monkeypatch.setattr(simulation, "add_frame_details", lambda *_: None)
    plain = simulation.build_model()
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
    env = FrameEnv(control=control)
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
    env = FrameEnv()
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
