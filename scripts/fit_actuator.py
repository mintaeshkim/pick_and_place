"""Fit native MuJoCo kp/kv offline; never connects to a physical robot."""

import argparse
import json
from pathlib import Path

import numpy as np

from so101.actuator import JOINTS
from so101.actuator_fit import ResponseModel, fit_gains, load_traces, split_traces


def comparison(response, before, after):
    baseline, fitted = response.metrics(before), response.metrics(after)
    return [
        dict(row, baseline_rmse=old["rmse"], baseline_first_0p5s_rmse=old["first_0p5s_rmse"])
        for old, row in zip(baseline, fitted, strict=True)
    ]


def plot_responses(response, baseline, fitted, output):
    import matplotlib.pyplot as plt

    old, new = response.predict(baseline), response.predict(fitted)
    figure, axes = plt.subplots(3, 2, figsize=(12, 10), layout="constrained")
    for joint, axis in zip(JOINTS, axes.flat, strict=True):
        indices = [i for i, trace in enumerate(response.traces) if trace.joint == joint]
        if not indices:
            axis.set_visible(False)
            continue
        i = indices[0]
        trace = response.traces[i]
        column = JOINTS.index(joint)
        factor = 180 / np.pi if column < 5 else 100 / np.diff(response.gripper_range)[0]
        offset = 0 if column < 5 else response.gripper_range[0]
        axis.plot(trace.times, trace.measured[:, column], color="black", label="Hardware feedback")
        axis.step(
            trace.command_times,
            trace.commands[:, column],
            where="post",
            alpha=0.5,
            label="Sent target",
        )
        axis.plot(trace.times, (old[i] - offset) * factor, label="Original kp=250, kv=5")
        axis.plot(trace.times, (new[i] - offset) * factor, label="Fitted native actuator")
        axis.set(
            title=joint,
            xlabel="Time since replay start (s)",
            ylabel="degrees" if column < 5 else "opening (0-100)",
        )
        axis.grid(alpha=0.2)
    axes.flat[0].legend(fontsize=8)
    figure.suptitle("Held-out response traces | fixed model, torque limits and command delays")
    figure.savefig(output, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-evaluations", type=int, default=50)
    parser.add_argument(
        "--fit-friction",
        action="store_true",
        help="also test native joint friction, without adding a servo layer",
    )
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output must be new or empty")
    args.output.mkdir(parents=True, exist_ok=True)
    traces, skipped = load_traces(args.data_root)
    training, validation = split_traces(traces)
    if not training or not validation:
        parser.error("both fitting and held-out response traces are required")
    train = ResponseModel(training, fit_friction=args.fit_friction)
    valid = ResponseModel(validation, fit_friction=args.fit_friction)
    try:
        print(f"Fitting {len(training)} traces; holding out {len(validation)} traces.", flush=True)
        fitted, optimizer = fit_gains(train, max_evaluations=args.max_evaluations)
        original = train.original
        joint_count = len({trace.joint for trace in validation})
        before = float(np.sqrt(np.sum(valid.residual(original) ** 2) / joint_count))
        after = float(np.sqrt(np.sum(valid.residual(fitted) ** 2) / joint_count))
        payload = {
            "schema_version": 1,
            "joint_order": list(JOINTS),
            "kp": fitted[:, 0].tolist(),
            "kv": fitted[:, 1].tolist(),
            "baseline_kp": original[:, 0].tolist(),
            "baseline_kv": original[:, 1].tolist(),
            "heldout_balanced_rmse_rad_before": before,
            "heldout_balanced_rmse_rad_after": after,
            "heldout_improved": after < before,
            **({"frictionloss_nm": fitted[:, 2].tolist()} if args.fit_friction else {}),
            "fixed_command_delay_s": train.delay_s.tolist(),
            "optimizer": optimizer,
            "training": comparison(train, original, fitted),
            "validation": comparison(valid, original, fitted),
            "skipped": skipped,
            "assumptions": [
                "Equivalent parameters conditional on existing model inertia, gravity, damping and torque limits; not hardware PID registers.",
                "Actual quantized command waveforms and host timestamps are replayed, including gradual returns.",
                "Delays stay at the existing 40 ms arm / 80 ms gripper values; measured motion onset is not added as another delay.",
                "Initial measured joint positions are used without retargeting; initial joint velocities are assumed zero.",
                "Training balances joints by their mean squared angular error; no reward, demonstration or algorithm is changed.",
                "Holdout errors are conditional on this small-step dataset, not a validation of maximum speed, grip force or deployment accuracy.",
            ],
        }
        (args.output / "actuator_profile.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n"
        )
        plot_responses(valid, original, fitted, args.output / "validation.png")
        print(
            json.dumps(
                {
                    "kp": payload["kp"],
                    "kv": payload["kv"],
                    "heldout_improved": after < before,
                    "rmse_rad_before": before,
                    "rmse_rad_after": after,
                    "optimizer": optimizer,
                },
                indent=2,
            ),
            flush=True,
        )
    finally:
        train.close()
        valid.close()


if __name__ == "__main__":
    main()
