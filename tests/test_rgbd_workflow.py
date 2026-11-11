import argparse
import csv
import json
import time

import numpy as np
import pytest

from envs.so101.realsense import PROFILES, Packet, RGBDFrame
from envs.so101.rgbd import RGBDCubeEstimator, matrix
from scripts import rgbd_camera


@pytest.mark.parametrize("fail", [False, True])
def test_benchmark_writes_real_coordinates_or_preserves_partial_failure(
    tmp_path, monkeypatch, fail
):
    from test_rgbd import camera_model, render_cube

    camera = camera_model() | {
        "serial_number": "software",
        "mode": "usb2-lowres",
        "profile": PROFILES["usb2-lowres"],
    }
    rgb, depth = render_cube(camera, np.array([0.0, 0.0, 0.5]))
    payload = {
        "camera": camera,
        "intrinsic": matrix(camera["color_intrinsic"]).tolist(),
        "distortion": [0.0] * 5,
        "image_size": [424, 240],
        "camera_to_table": np.eye(4).tolist(),
        "cube_size_m": 0.0318,
    }
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps(payload))

    class Camera:
        counter = 0
        metadata = camera

        def __init__(self, *args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, **kwargs):
            self.counter += 1
            now = time.perf_counter_ns()
            packet = Packet(None, self.counter, 0.0, "hardware_clock", now, None, {})
            return RGBDFrame(rgb, depth, packet, packet, 0.0, "host callbacks")

    class Estimator(RGBDCubeEstimator):
        count = 0

        def estimate(self, *args):
            self.count += 1
            if fail and self.count == 2:
                raise RuntimeError("simulated processing failure")
            return super().estimate(*args)

    monkeypatch.setattr(rgbd_camera, "RealSenseRGBD", Camera)
    monkeypatch.setattr(rgbd_camera, "RGBDCubeEstimator", Estimator)
    args = argparse.Namespace(
        calibration=calibration, output=tmp_path / "result", command="benchmark", seconds=0.12
    )
    if fail:
        with pytest.raises(RuntimeError, match="simulated"):
            rgbd_camera.measurement(args)
    else:
        rgbd_camera.measurement(args)
    session = json.loads((args.output / "session.json").read_text())
    assert session["status"] == ("failed" if fail else "completed")
    folder = args.output / "point_000"
    with (folder / "observations.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) >= 1
    assert all(row["detected"] == "1" for row in rows)
    assert abs(float(rows[0]["z_m"]) - 0.5) < 0.003
    assert (folder / "frame.json").is_file()
    assert (folder / "frame.npz").is_file()
