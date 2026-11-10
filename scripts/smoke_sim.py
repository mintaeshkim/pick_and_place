"""Run a short headless-compatible simulation smoke test."""

import numpy as np

from envs.so101.env import SO101GoalEnv


def main() -> None:
    env = SO101GoalEnv(observation_source="vision", image_size=(240, 320))
    observation, info = env.reset(seed=0)
    action = np.zeros(6, dtype=np.float32)
    for _ in range(10):
        observation, _, _, _, info = env.step(action)

    print(
        {
            "state_shape": observation["observation"].shape,
            "cube_detected": info["cube_detected"],
            "vision_error_m": float(
                np.linalg.norm(info["cube_position_true_m"] - info["cube_position_estimated_m"])
            ),
            "goal_distance_m": info["goal_distance_m"],
        }
    )
    env.close()


if __name__ == "__main__":
    main()
