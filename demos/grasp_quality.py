"""Check saved demo actions against the real collision geoms at every MuJoCo physics tick."""

from copy import copy

import mujoco
import numpy as np

MAX_CLOSE_SLIDE_MM = 5.0  # demo quality only; never a reward, stage or action filter in RL


def measure_grasp(env, demo):
    """Peak planar displacement is relative to the last observation before issuing close."""
    w = env.world
    seed = demo.metadata["seed"]
    start, end = (demo.metadata[key] for key in ("close_at", "close_end"))
    if not (
        1 <= start <= end <= len(demo.actions)
        and np.all(demo.actions[: start - 1, -1] >= 0)
        and np.all(demo.actions[start - 1 : end, -1] < 0)
        and np.all(demo.actions[start - 1 : end, :-1] == 0)
        and end - start + 1 == demo.metadata["phase_steps"]["close"]
    ):
        raise ValueError(f"Invalid open/close interval in demo {seed}")
    env.reset(seed=seed)
    shadow = copy(w.data)
    # The ordinary env applies the recorded actions with its real controller and delay.
    # Replay those same held motor targets one physics tick at a time to catch brief touches.
    sides = np.zeros(w.model.ngeom, dtype=np.uint8)
    for bit, geoms in enumerate(w.finger_geoms):
        sides[list(geoms)] = 1 << bit
    pre = pre25 = lag = 0
    first = None
    peak = peak25 = 0.0
    for step, action in enumerate(demo.actions[:end], 1):
        if step == start:
            xy0 = w.cube_position[:2]
        env.step(action)
        shadow.ctrl[:] = w.data.ctrl
        for tick in range(w.substeps):
            mujoco.mj_step(w.model, shadow)
            last = tick + 1 == w.substeps
            if step < start + w.command_delay_steps[5]:
                hits = 0
                for a, b in shadow.contact.geom:
                    if a == w.cube_geom:
                        hits |= int(sides[b])
                    elif b == w.cube_geom:
                        hits |= int(sides[a])
                if step < start:
                    pre |= hits
                    if last:
                        pre25 |= hits
                    if hits and first is None:
                        first = (step - 1) * w.substeps + tick + 1
                else:
                    lag |= hits  # first close issued but not yet applied
            if step >= start:
                slide = float(1000 * np.linalg.norm(shadow.xpos[w.cube_body, :2] - xy0))
                peak = max(peak, slide)
                if last:
                    peak25 = max(peak25, slide)
        if not np.array_equal(shadow.qpos, w.data.qpos) or not np.allclose(
            w.cube_position, demo.achieved_goals[step], rtol=0, atol=1e-6
        ):
            raise ValueError(f"Grasp replay diverged: seed {seed}, step {step}")
    return {
        "preclose_fixed_contact": bool(pre & 1),
        "preclose_moving_contact": bool(pre & 2),
        "preclose_contact_25hz": bool(pre25),
        "first_preclose_contact_tick": first,
        "contact_during_close_delay": bool(lag),
        "close_peak_xy_mm": peak,
        "close_peak_xy_mm_25hz": peak25,
    }


def reject_grasp(metrics):
    if (
        metrics["preclose_fixed_contact"]
        or metrics["preclose_moving_contact"]
        or metrics["contact_during_close_delay"]
    ):
        return "contact_before_close"
    if metrics["close_peak_xy_mm"] > MAX_CLOSE_SLIDE_MM:
        return "cube_slid_during_close"
    return ""
