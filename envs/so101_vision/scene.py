"""Render wrist and external RGB from the visual scene."""

from collections.abc import Mapping

from numpy.typing import NDArray

from envs.so101_state.env import SO101GoalEnv
from envs.so101_state.simulation import ASSETS

__all__ = ["ASSETS", "CAMERA_NAMES", "RENDER_SIZE", "RENDER_SIZES", "make_scene", "render_views"]

RENDER_SIZE = (240, 424)
RENDER_SIZES = {"wrist": (360, 640), "external": (480, 640)}
CAMERA_NAMES = {"wrist": "wrist_cam", "external": "scene_camera"}
LEGACY_CAMERA_GEOMETRY = {
    view: {"render_size": list(RENDER_SIZE), "fovy_deg": fovy}
    for view, fovy in (("wrist", 73.5), ("external", 42.0))
}


def make_scene(image_size: tuple[int, int] = RENDER_SIZES["external"]) -> SO101GoalEnv:
    return SO101GoalEnv(render_mode="rgb_array", image_size=image_size)


def render_views(
    scene: SO101GoalEnv, image_sizes: Mapping[str, tuple[int, int]] | None = None
) -> dict[str, NDArray]:
    return {
        view: scene.world.render(camera, None if image_sizes is None else image_sizes[view])
        for view, camera in CAMERA_NAMES.items()
    }
