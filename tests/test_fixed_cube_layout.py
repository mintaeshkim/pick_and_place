from collections import Counter
from dataclasses import asdict

import mujoco
import numpy as np
import pytest

from config import FIXED_FRAME_GOAL_M, LEGACY_PLACEMENT, LEGACY_XML, TaskConfig
from demos.collect import coverage_targets
from task.env import START_SIDES, FrameEnv, VisualFrameEnv, frame_side


def test_actual_table_edge_cube_and_three_reset_regions():
    counts = Counter()
    with FrameEnv(dynamics_dr=True, actuator_dr=True) as env:
        w = env.world
        assert env.task.placement_rule == LEGACY_PLACEMENT and env.task.robot_xml == LEGACY_XML
        np.testing.assert_array_equal(env.actuation.nominal_kp, [250] * 6)
        np.testing.assert_array_equal(env.actuation.nominal_kd, [5] * 6)
        assert env.actuation.ranges == {"kp_scale": [0.8, 1.2], "kd_scale": [0.8, 1.2]}
        for seed in range(300):
            obs, info = env.reset(seed=seed)
            center = w.data.xpos[w.frame_body]
            edge = w.data.geom_xpos[w.table_geom, 0] - w.model.geom_size[w.table_geom, 0]
            assert center[0] - edge == pytest.approx(0.20)
            assert center[1] == w.data.site("so101_mount").xpos[1]
            np.testing.assert_allclose(center[2], w.table_z, atol=1e-12)
            np.testing.assert_array_equal(w.data.xmat[w.frame_body], np.eye(3).ravel())
            np.testing.assert_allclose(obs["desired_goal"], FIXED_FRAME_GOAL_M)
            assert info["frame_yaw_deg"] == info["table_height_mm"] == 0
            assert abs(info["cube_yaw_deg"]) <= 5
            assert w.model.geom_type[w.cube_geom] == mujoco.mjtGeom.mjGEOM_BOX
            np.testing.assert_allclose(w.model.geom_size[w.cube_geom] * 2, 0.030)
            assert env.action_space.shape == (6,) and w.joint_state()[4] == pytest.approx(-90)
            assert env._separated(w.cube_position, obs["desired_goal"])
            counts[frame_side(w.cube_position, center)] += 1
        assert set(counts) == set(START_SIDES) and min(counts.values()) >= 65
        with pytest.raises(ValueError, match="between"):
            env.reset(options={"cube_xy_m": [0.16, 0], "goal_xyz_m": FIXED_FRAME_GOAL_M})
        with pytest.raises(ValueError, match="fixed frame"):
            env.reset(options={"cube_xy_m": [0.27, 0], "goal_xyz_m": [0.20, 0, 0.015]})
        with pytest.raises(ValueError, match="height"):
            env.reset(options={"table_height_mm": 5})
        for xy in ([0.27, 0], [0.18, -0.10], [0.18, 0.10]):
            env.reset(options={"cube_xy_m": xy, "goal_xyz_m": np.float32(FIXED_FRAME_GOAL_M)})
        assert TaskConfig.from_saved(asdict(env.task)) == env.task
        assert coverage_targets(15, fixed_frame=True) == dict.fromkeys(
            [(side, 0) for side in START_SIDES], 5
        )


def test_rgb_and_state_reset_to_same_fixed_layout_despite_dr():
    with (
        FrameEnv(dynamics_dr=True, actuator_dr=True) as state,
        VisualFrameEnv(dynamics_dr=True, actuator_dr=True, visual_dr=True) as visual,
    ):
        for seed in range(1_000_000, 1_000_006):
            _, a = state.reset(seed=seed)
            _, b = visual.reset(seed=seed)
            for key in ("cube_position_true_m", "goal_xyz_m", "cube_yaw_deg", "frame_yaw_deg"):
                np.testing.assert_array_equal(a[key], b[key])
        assert not TaskConfig.from_saved({}).fixed_frame
