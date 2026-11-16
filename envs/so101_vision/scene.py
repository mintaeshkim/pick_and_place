"""Render wrist and external RGB from the visual scene."""

from numpy.typing import NDArray

from envs.so101_state.env import SO101GoalEnv
from envs.so101_state.simulation import ASSETS

__all__ = ["ASSETS", "RENDER_SIZE", "make_scene", "render_views"]

RENDER_SIZE = (240, 424)


def make_scene(image_size: tuple[int, int] = RENDER_SIZE) -> SO101GoalEnv:
    return SO101GoalEnv(render_mode="rgb_array", image_size=image_size)


def render_views(scene: SO101GoalEnv) -> dict[str, NDArray]:
    return {
        "wrist": scene.world.render("wrist_cam"),
        "external": scene.world.render("scene_camera"),
    }
