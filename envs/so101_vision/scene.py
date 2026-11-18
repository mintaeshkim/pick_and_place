"""Render wrist and external RGB from the visual scene."""

from numpy.typing import NDArray

from envs.so101_state.env import SO101GoalEnv
from envs.so101_state.simulation import ASSETS

__all__ = ["ASSETS", "CAMERA_NAMES", "RENDER_SIZE", "make_scene", "render_views"]

RENDER_SIZE = (240, 424)
CAMERA_NAMES = {"wrist": "wrist_cam", "external": "scene_camera"}


def make_scene(image_size: tuple[int, int] = RENDER_SIZE) -> SO101GoalEnv:
    return SO101GoalEnv(render_mode="rgb_array", image_size=image_size)


def render_views(scene: SO101GoalEnv) -> dict[str, NDArray]:
    return {view: scene.world.render(camera) for view, camera in CAMERA_NAMES.items()}
