"""Visual-only Lego details for the shared scene; contact shapes stay unchanged."""

import mujoco

SCENE_APPEARANCE = "white-lego-v3"
DECOR = {"contype": 0, "conaffinity": 0, "group": 2, "mass": 0}


def add_cube_details(cube: mujoco.MjsBody) -> None:
    half = cube.geoms[0].size[0]
    for i in range(4):
        for j in range(4):
            cube.add_geom(
                name=f"decor_cube_stud_{i}_{j}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[(i - 1.5) * half / 2, (j - 1.5) * half / 2, half + 0.0008],
                size=[0.00235, 0.0008, 0],
                material="cube",
                **DECOR,
            )


def add_frame_details(frame: mujoco.MjsBody, outer_half: float, height: float) -> None:
    pitch = 2 * outer_half / 14
    for i in range(14):
        for j in range(14):
            if 2 <= i < 12 and 2 <= j < 12:
                continue
            frame.add_geom(
                name=f"decor_frame_stud_{i}_{j}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[(i - 6.5) * pitch, (j - 6.5) * pitch, height + 0.0008],
                size=[0.00235, 0.0008, 0],
                material="goal_frame",
                **DECOR,
            )
