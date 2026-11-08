"""Measure environment rollout throughput without training a policy."""

import argparse
import time

import numpy as np

from pick_and_place.so101 import NormalizedEnv, PickAndPlaceEnv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=("oracle", "vision"), default="oracle")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--height", type=int, default=120)
    args = parser.parse_args()

    env = NormalizedEnv(
        PickAndPlaceEnv(
            observation_source=args.source,
            include_pixels=False,
            image_size=(args.height, args.width),
        )
    )
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    env.reset(seed=0)
    started = time.perf_counter()
    for _ in range(args.steps):
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            env.reset()
    elapsed = time.perf_counter() - started
    env.close()
    print({"source": args.source, "steps": args.steps, "steps_per_second": args.steps / elapsed})


if __name__ == "__main__":
    main()
