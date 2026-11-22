"""Render wrist and external RGB from the visual scene."""

from collections.abc import Mapping

import mujoco
from numpy.typing import NDArray

from envs.so101_state.env import SO101GoalEnv
from envs.so101_state.simulation import ASSETS
from envs.so101_vision.appearance import SCENE_APPEARANCE

__all__ = ["ASSETS", "CAMERA_NAMES", "RENDER_SIZES", "make_scene", "render_views"]

RENDER_SIZES = {"wrist": (360, 640), "external": (480, 640)}
CAMERA_NAMES = {"wrist": "wrist_cam", "external": "scene_camera"}
LEGACY_RENDER_CONFIG = {"msaa_samples": 4, "shadows": True}


def saved_camera_geometry(geometry: dict) -> dict:
    # Checkpoints made before recording the external lens height used 40.5 cm.
    return {**geometry, "external": {"height_m": 0.405, **geometry["external"]}}


def render_config(scene: SO101GoalEnv) -> dict:
    world = scene.world
    return {
        "msaa_samples": int(world.model.vis.quality.offsamples),
        "shadows": bool(world.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]),
        "appearance": SCENE_APPEARANCE,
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
