"""Run a short headless-compatible simulation smoke test."""

import numpy as np

from so101_pick_place import PickAndPlaceEnv


def main() -> None:
    env = PickAndPlaceEnv(image_size=(240, 320))
    observation, info = env.reset(seed=0)
    action = np.array([0, 0, 0, 0, 0, 60], dtype=np.float32)
    for _ in range(10):
        observation, _, _, _, info = env.step(action)

    print(
        {
            "state_shape": observation["state"].shape,
            "cube_detected": info["cube_detected"],
            "vision_error_m": float(
                np.linalg.norm(info["cube_position_true_m"] - info["cube_position_estimated_m"])
            ),
            "safety_intervened": info["safety_intervened"],
        }
    )
    env.close()


if __name__ == "__main__":
    main()
