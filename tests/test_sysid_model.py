from dataclasses import replace
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from config import LEGACY_PLACEMENT, LEGACY_XML, SYSID_XML
from demos.collect import ScriptedDemonstrator
from demos.dataset import DemoDataset, DemoError, PlacementMiss, _replay_episode
from demos.retarget import track
from task.env import ARCHIVED_TASK, SO101_TASK, FrameEnv
from task.world import ASSETS


def test_sysid_xml_changes_only_six_gain_pairs_and_preserves_the_queue():
    folder = ASSETS / "robotstudio_so101"
    original, fitted = (ET.parse(folder / name).getroot() for name in (LEGACY_XML, SYSID_XML))
    gains = []
    for actuator in fitted.findall("./actuator/position"):
        gains.append([float(actuator.attrib.pop(key)) for key in ("kp", "kv")])
    assert ET.tostring(fitted) == ET.tostring(original)
    assert gains == [
        [12.77, 0.42],
        [16.68, 1.49],
        [16.78, 4.73],
        [13.04, 0.49],
        [12.11, 0.25],
        [37.84, 2.32],
    ]
    with FrameEnv(
        task=replace(SO101_TASK, robot_xml=SYSID_XML), dynamics_dr=True, actuator_dr=True
    ) as env:
        np.testing.assert_array_equal(
            np.c_[env.actuation.nominal_kp, env.actuation.nominal_kd], gains
        )
        env.reset(seed=1_000_000)
        assert env.world.command_delay_steps == [1] * 6
        assert env.task.fps == 25
        assert np.all(env.world.model.actuator_gainprm[:5, 0] <= 25)
        assert -env.world.model.actuator_biasprm[2, 2] <= 2.5 < env.actuation.nominal_kd[2]


def test_retarget_records_only_actual_transitions():
    # This historical A/B isolates gain changes; keep both sides on that original goal.
    task = replace(ARCHIVED_TASK, placement_rule=LEGACY_PLACEMENT)
    with FrameEnv(task=replace(task, robot_xml=LEGACY_XML)) as old:
        source = ScriptedDemonstrator(old).collect(50_002)
    assert source is not None
    with FrameEnv(task=replace(task, robot_xml=SYSID_XML)) as env:
        with pytest.raises(PlacementMiss):
            _replay_episode(env, source)
        actions = track(env, source)
        assert actions is not None and np.max(abs(actions)) <= 1
        recorded = _replay_episode(env, replace(source, actions=actions))
        assert env.picked and recorded.terminated[-1]
        assert np.array_equal(_replay_episode(env, recorded).observations, recorded.observations)
        assert not np.array_equal(recorded.observations, source.observations)
        recorded.metadata["robot_xml"] = SYSID_XML
        with pytest.raises(DemoError, match="one known robot XML"):
            _ = DemoDataset((source, recorded)).task_config
