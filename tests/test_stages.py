"""Adversarial sequences, nominal command replay, and the no-oracle deployment contract."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from config import LEGACY_PLACEMENT, ORDERED_PLACEMENT, STATE_PHASES
from demos.dataset import DemoDataset, DemoError, DemoSource, audit_stages, verified_stage_demos
from task.env import ARCHIVED_TASK, FrameEnv
from task.stages import PlacementProgress, grasp_windows


def test_phase_demo_replay_appends_only_the_live_phase_to_each_observation():
    source = DemoSource.load(Path(__file__).resolve().parents[1] / "data/ordered-demos/demos.npz")
    demo = next(ep for ep in source.dataset.episodes if ep.metadata["seed"] == 50_001)
    source = replace(source, dataset=DemoDataset((demo,)))
    (plain,), summary = audit_stages(source)
    (tagged,), other = audit_stages(source, observe_phase=True)
    assert summary == other
    for name in ("actions", "terminated", "rewards", "achieved_goals", "desired_goal"):
        np.testing.assert_array_equal(getattr(plain, name), getattr(tagged, name))
    np.testing.assert_array_equal(tagged.observations[:, :37], plain.observations)
    row = summary["trials"][0]
    expected = np.zeros(len(demo.actions) + 1, dtype=int)
    expected[row["aligned_at"] :] = 1
    expected[row["lifted_at"] :] = 2
    np.testing.assert_array_equal(tagged.observations[:, 37:], np.eye(3)[expected])
    with FrameEnv(task=ARCHIVED_TASK, observe_phase=True) as env:
        np.testing.assert_array_equal(tagged.for_replay(env).observations, tagged.observations)
        with pytest.raises(DemoError, match="observation width"):
            plain.for_replay(env)


def test_phase_resets_on_retry_without_changing_the_underlying_transition():
    old = DemoDataset.load(Path(__file__).resolve().parents[1] / "data/sysid-40ms/demos.npz")
    demo = next(ep for ep in old.episodes if ep.metadata["seed"] == 50_001)
    with (
        FrameEnv(task=ARCHIVED_TASK) as baseline,
        FrameEnv(task=ARCHIVED_TASK, observe_phase=True) as tagged,
    ):
        baseline.reset(seed=50_001)
        obs, _ = tagged.reset(seed=50_001)
        assert tagged.observation_space.contains(obs)
        np.testing.assert_array_equal(obs["observation"][37:], [1, 0, 0])
        retry = False
        for act in demo.actions:
            before, r, done, timeout, i = baseline.step(act)
            after, r2, done2, timeout2, j = tagged.step(act)
            np.testing.assert_array_equal(after["observation"][:37], before["observation"])
            np.testing.assert_array_equal(
                after["observation"][37:], [j["task_phase"] == s for s in STATE_PHASES]
            )
            assert (r, done, timeout, i["task_phase"]) == (r2, done2, timeout2, j["task_phase"])
            retry |= j["task_phase"] == "align" and j["aligned_at"] > 0
        assert retry
        np.testing.assert_array_equal(tagged.reset(seed=50_002)[0]["observation"][37:], [1, 0, 0])
    with pytest.raises(ValueError, match="ordered placement"):
        FrameEnv(task=old.task_config, observe_phase=True)


def tick(progress, step, **changes):
    signals = {
        "aligned": False,
        "at_cube": False,
        "steady": True,
        "close": False,
        "bilateral": False,
        "lifted": False,
        "over_frame": False,
        "dropped_outside": False,
    }
    progress.advance(step, **{**signals, **changes})


def ready():
    p = PlacementProgress()
    for i in (1, 2):
        tick(p, i, aligned=True, at_cube=True)
    assert p.phase == "pick"
    return p


def test_need_stable_open_alignment_before_the_close_was_issued():
    p = PlacementProgress()
    tick(p, 1, aligned=True, at_cube=True)
    tick(p, 2, aligned=True, at_cube=True, steady=False)
    tick(p, 3, aligned=True, at_cube=True)
    assert p.phase == "align"
    for i in (4, 5, 6):
        tick(p, i, close=True, at_cube=True, bilateral=True, lifted=True)
    assert p.phase == "align" and not p.grasped_at and not p.lifted_at
    for i in (7, 8):
        tick(p, i, aligned=True, at_cube=False)  # aligned but still above cube height
    tick(p, 9, close=True, at_cube=True, bilateral=True)  # close was issued too high
    assert p.phase == "align" and p.last_retry == "closed_before_grasp_window"


def test_grasp_requires_both_fingers_and_a_sustained_lift_then_retries_after_a_drop():
    p = ready()
    tick(p, 3, close=True, at_cube=True, bilateral=False)
    assert not p.grasped_at
    tick(p, 4, close=True, at_cube=True, bilateral=True)
    assert p.grasped_at == 4 and p.phase == "pick"
    tick(p, 5, close=True, bilateral=True, lifted=True)
    assert not p.lifted_at
    tick(p, 6, close=True, bilateral=True, lifted=False)
    tick(p, 7, close=True, bilateral=True, lifted=True)
    tick(p, 8, close=True, bilateral=True, lifted=True)
    assert p.lifted_at == 8 and p.phase == "carry_place"
    released_early = replace(p)
    tick(released_early, 9, over_frame=True)  # ballistic arrival, not a carry
    assert not released_early.carried and released_early.phase == "align"
    tick(p, 9, bilateral=True, over_frame=True)
    assert p.carried and p.carried_at == 9
    tick(p, 10, dropped_outside=True)
    assert p.lifted_at == 8 and p.phase == "align"  # not eligible to push the cube to success
    assert not p.carried
    for i in (11, 12):
        tick(p, i, aligned=True, at_cube=True)
    assert p.phase == "pick" and not p.pinched


def test_sweeping_past_or_losing_contact_cannot_bank_a_future_lift():
    p = ready()
    tick(p, 3, close=True, at_cube=True)
    tick(p, 4, close=True, at_cube=False)
    tick(p, 5, close=True, bilateral=True, lifted=True)
    assert p.phase == "align" and not p.lifted_at
    p = ready()
    tick(p, 3, close=True, at_cube=True, bilateral=True)
    tick(p, 4, close=True, bilateral=False, lifted=True)
    assert p.phase == "align" and p.last_retry == "lost_grasp_before_lift"


def test_grasp_window_checks_real_jaw_span_uprightness_and_height():
    cube = np.array([0.0, 0.0, 0.015])
    w = SimpleNamespace(
        cube_geom=0,
        gripper_body=0,
        jaw_tips=[0, 1],
        model=SimpleNamespace(geom_size=np.array([[0.015] * 3])),
        data=SimpleNamespace(
            geom_xpos=np.array([[-0.02, 0.0, 0.02], [0.06, 0.0, 0.03]]),
            xmat=np.eye(3).reshape(1, 9),
        ),
    )
    assert grasp_windows(w, cube, cube) == (True, True)
    assert grasp_windows(w, cube + [0, 0, 0.03], cube) == (True, False)
    assert grasp_windows(w, cube + [0.016, 0, 0], cube) == (False, False)
    w.data.xmat[0, 8] = np.cos(np.deg2rad(25))
    assert grasp_windows(w, cube, cube) == (False, False)
    w.data.xmat[0, 8] = 1
    w.data.geom_xpos[:, 0] += 0.04  # TCP still looks centered; both tips are on the same side
    assert grasp_windows(w, cube, cube) == (False, False)


def test_legacy_success_labels_are_not_training_positives_without_physical_replay():
    path = Path(__file__).resolve().parents[1] / "data/sysid-40ms/demos.npz"
    original = DemoSource.load(path)
    selected = tuple(d for d in original.dataset.episodes if d.metadata["seed"] in (50_022, 50_031))
    source = replace(original, dataset=DemoDataset(selected))
    assert source.dataset.task_config.placement_rule == LEGACY_PLACEMENT
    with (
        FrameEnv(task=ARCHIVED_TASK) as env,
        pytest.raises(DemoError, match="before using its labels"),
    ):
        selected[0].for_replay(env)
    verified, report = audit_stages(source)
    assert [d.metadata["seed"] for d in verified] == [50_022]
    assert verified[0].metadata["placement_rule"] == ORDERED_PLACEMENT
    row = next(r for r in report["trials"] if r["seed"] == 50_022)
    assert (
        0
        < row["aligned_at"]
        < row["grasped_at"]
        < row["lifted_at"]
        <= row["carried_at"]
        < row["placed_at"]
    )
    with pytest.raises(DemoError, match="1/2"):
        verified_stage_demos(source)


def test_extra_observations_do_not_advance_gates_or_mask_the_gripper_command():
    with FrameEnv(task=ARCHIVED_TASK) as env:
        obs, info = env.reset(seed=42)
        assert info["task_phase"] == "align" and obs["observation"].shape == (37,)
        env.progress.align_ticks = 1
        for _ in range(3):
            env._observation()
        assert env.progress.align_ticks == 1 and env.progress.phase == "align"
        action = np.array([0, 0, 0, 0, 0, -1.0], np.float32)
        _, _, done, _, info = env.step(action)
        assert not done and info["gripper_target"] == 0 and info["task_phase"] == "align"
        np.testing.assert_array_equal(info["normalized_action"], action)
        env.reset(seed=43)
        assert env.progress == PlacementProgress()
