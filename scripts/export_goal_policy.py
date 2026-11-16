"""Export actor, frozen normalization, and environment contract from a goal checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from envs.so101_state.config import ControlConfig
from envs.so101_state.goal_policy import GoalJointPolicy
from envs.so101_state.simulation import LEGACY_STATE_SCENE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    source = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    configuration = json.loads((args.checkpoint.parent / "run_config.json").read_text())
    action_mode = ControlConfig(**configuration["control_config"]).joint_action_mode
    if source.get("stage") != "online" or configuration.get("action_mode") != action_mode:
        parser.error("expected an online SO-101 joint-action goal checkpoint")
    payload = {
        "schema_version": 1,
        "format": "so101_goal_joint_actor",
        "training_step": int(source["step"]),
        "agent_type": source["agent_type"],
        "action_mode": action_mode,
        "scene": configuration.get("scene", LEGACY_STATE_SCENE),
        "actor": source["agent"]["actor"],
        "normalizer": source["normalizer"],
        "agent_config": source["agent_config"],
        "reward_config": configuration.get("reward_config", {"command_change_weight": 0.0}),
        **{
            key: configuration[key]
            for key in ("goal_spec", "control_config", "task_config", "actuator_parameters")
        },
        "source_checkpoint": args.checkpoint.name,
        "source_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
    }
    GoalJointPolicy(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(
        json.dumps(
            {
                "policy": str(args.output.resolve()),
                "training_step": payload["training_step"],
                "bytes": args.output.stat().st_size,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
