"""Compare placement, lift and wall time on the same evaluation seeds."""

import argparse
import csv
import json
from pathlib import Path


def read_evaluations(run: Path) -> dict:
    path = run / "evaluation_time.csv"
    if not path.exists():
        path = run / "evaluation.csv"
    if not path.exists():
        return {}
    with path.open() as stream:
        return {
            int(row["step"]): {
                "step": int(row["step"]),
                "placement": float(row["success_rate"]),
                "lift": float(row["lift_success_rate"]),
                "elapsed_seconds": float(row["elapsed_seconds"])
                if "elapsed_seconds" in row
                else None,
                "transitions_per_second": float(row["transitions_per_second"])
                if "transitions_per_second" in row
                else None,
            }
            for row in csv.DictReader(stream)
            if row.get("lift_success_rate")
        }


def summarize(rows: dict) -> dict:
    ordered = [rows[k] for k in sorted(rows)]
    return {
        "latest": ordered[-1] if ordered else None,
        "best": max(ordered, key=lambda row: (row["placement"], row["lift"]), default=None),
        "first_90": next((row for row in ordered if row["placement"] >= 0.90), None),
        "first_100": next((row for row in ordered if row["placement"] == 1.0), None),
    }


def compare(reference: Path, candidate: Path) -> dict:
    configs = [
        json.loads((run / "run_config.json").read_text())["training_config"]
        for run in (reference, candidate)
    ]
    for key in ("seed", "evaluation_interval", "evaluation_episodes"):
        if configs[0][key] != configs[1][key]:
            raise ValueError(f"evaluation settings differ: {key}")
    previous, current = read_evaluations(reference), read_evaluations(candidate)
    step = max(previous.keys() & current.keys(), default=None)
    return {
        "reference": {"run": str(reference), **summarize(previous)},
        "candidate": {"run": str(candidate), **summarize(current)},
        "latest_matched": {"reference": previous[step], "candidate": current[step]}
        if step is not None
        else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(compare(args.reference, args.candidate), indent=2) + "\n"
    if args.output:
        temp = args.output.with_suffix(".tmp")
        temp.write_text(report)
        temp.replace(args.output)
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
