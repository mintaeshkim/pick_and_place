"""An elevated work surface changes reach and contact geometry, not reset XY or camera mounts."""

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from config import CONTROLLED_PLACEMENT, TABLE_HEIGHTS_MM
from demos.table_heights import height_quotas
from task.env import ARCHIVED_TASK, FrameEnv

TASK = replace(
    ARCHIVED_TASK, table_heights_mm=TABLE_HEIGHTS_MM, placement_rule=CONTROLLED_PLACEMENT
)


def test_height_changes_support_not_xy_robot_or_cameras():
    with FrameEnv(task=ARCHIVED_TASK) as nominal, FrameEnv(task=TASK) as env:
        _, ref = nominal.reset(seed=31)
        w = env.world
        for h in (10, 0, 5, 0):
            obs, info = env.reset(seed=31, options={"table_height_mm": h})
            dz = h / 1000
            assert w.table_z == pytest.approx(dz)
            assert w.data.xpos[w.frame_body, 2] == pytest.approx(dz)
            for key in ("cube_position_true_m", "goal_xyz_m"):
                np.testing.assert_allclose(info[key], ref[key] + [0, 0, dz], atol=1e-10)
            assert np.array_equal(w.data.cam_xpos, nominal.world.data.cam_xpos)
            assert np.array_equal(w.joint_state(), nominal.world.joint_state())
            assert (info["cube_yaw_deg"], info["frame_yaw_deg"]) == (
                ref["cube_yaw_deg"],
                ref["frame_yaw_deg"],
            )
            assert obs["desired_goal"][2] == pytest.approx(dz + TASK.table_goal_height_m)
            for _ in range(12):
                env.step(np.zeros(env.action_space.shape, np.float32))
            assert w.table_geom in w.cube_contacts
            assert abs(w.cube_position[2] - w.cube_half_extents[2] - dz) < 0.001
        with pytest.raises(ValueError, match="height"):
            env.reset(seed=31, options={"table_height_mm": 20})
        with pytest.raises(ValueError, match="on the table"):
            env.reset(
                seed=31,
                options={
                    "table_height_mm": 10,
                    "cube_xy_m": ref["cube_position_true_m"][:2],
                    "goal_xyz_m": ref["goal_xyz_m"],
                },
            )


@pytest.mark.parametrize("h", TABLE_HEIGHTS_MM)
def test_lift_and_release_use_surface_not_world_zero(h):
    with FrameEnv(task=TASK) as env:
        env.reset(seed=31, options={"table_height_mm": h})
        w, judge = env.world, env.controlled
        fake = SimpleNamespace(
            substeps=w.substeps,
            apply=lambda command, nstep: None,
            cube_position=np.array([0.0, 0.0, 0.0]),
            cube_half_extents=np.full(3, 0.015),
            cube_contacts={1, 2},
            fixed_jaw_geoms={1},
            moving_jaw_geoms={2},
        )
        dz = h / 1000
        for gap, lifted in ((0.018, False), (0.020, True)):
            fake.cube_position[2] = dz + gap + 0.015
            judge.advance(fake, None)
            assert bool(judge.lift_tick) == lifted
        # Actual cube geometry over the center of the opening; 9 mm passes and 11 mm fails.
        for gap, reason in ((0.009, ""), (0.011, "release_above_10mm")):
            env.reset(seed=31, options={"table_height_mm": h})
            judge = env.controlled
            judge.tick = judge.lift_tick = w.substeps
            q = w.data.qpos[w.cube_qadr : w.cube_qadr + 3]
            q[:] = [*env.goal_xyz[:2], dz + w.cube_half_extents[2] + gap]
            mujoco.mj_forward(w.model, w.data)
            judge._sample(w)
            assert judge.release_height == pytest.approx(gap)
            assert judge.failure == reason


def test_seeded_height_matches_across_dr_and_quotas_cover_every_bin():
    with FrameEnv(task=TASK) as a, FrameEnv(task=TASK, dynamics_dr=True, actuator_dr=True) as b:
        seeds = range(1_000_000, 1_000_100)
        heights = [a.reset(seed=s)[1]["table_height_mm"] for s in seeds]
        assert heights == [b.reset(seed=s)[1]["table_height_mm"] for s in seeds]
        assert set(heights) == set(TABLE_HEIGHTS_MM)
    quotas = height_quotas()
    assert [sum(q.values()) for q in quotas.values()] == [34, 33, 33]
    cells = sum(map(Counter, quotas.values()), Counter())
    assert set(cells.values()) == {10}
    assert Counter(side for side, _ in cells.elements()) == {"+y": 40, "-y": 40, "base": 20}
