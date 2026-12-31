from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
from pathlib import Path


SEEDS = (2021, 2022, 2023)
ATTEMPTS = range(6)
BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 20261210


def finite_mean(values):
    selected = [float(value) for value in values if math.isfinite(float(value))]
    return statistics.mean(selected) if selected else math.nan


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--method", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()

    aliases = [
        row["alias"]
        for row in csv.DictReader(args.manifest.open(), delimiter="\t")
    ]
    rows = list(csv.DictReader(args.metrics.open()))
    index = {}
    for row in rows:
        key = (row["alias"], int(row["seed"]), int(row["attempt"]))
        if key in index:
            raise RuntimeError(f"duplicate request key: {key}")
        index[key] = row
    expected = {
        (alias, seed, attempt)
        for alias in aliases
        for seed in SEEDS
        for attempt in ATTEMPTS
    }
    if set(index) != expected:
        raise RuntimeError(
            f"request ledger mismatch missing={len(expected-set(index))} extra={len(set(index)-expected)}"
        )

    groups = []
    for alias in aliases:
        selected = [
            index[(alias, seed, attempt)]
            for seed in SEEDS
            for attempt in ATTEMPTS
        ]
        valid = [int(row["valid"]) for row in selected]
        steric = [int(row["steric"]) for row in selected]
        joint = [int(row["joint"]) for row in selected]
        completions = []
        for seed in SEEDS:
            seed_rows = [index[(alias, seed, attempt)] for attempt in ATTEMPTS]
            completions.append(int(sum(int(row["valid"]) for row in seed_rows) >= 3))
        qed = [float(row["qed"]) for row in selected]
        groups.append(
            {
                "method": args.method,
                "alias": alias,
                "attempts": 18,
                "validity": statistics.mean(valid),
                "completion": statistics.mean(completions),
                "steric_yield": statistics.mean(steric),
                "joint_feasible_yield": statistics.mean(joint),
                "qed_attempt_weighted": sum(x for x in qed if math.isfinite(x)) / 18,
                "qed_valid": finite_mean(qed),
                "bond_error": finite_mean(float(row["bond"]) for row in selected),
                "minpl": finite_mean(float(row["minpl"]) for row in selected),
                "clash25": finite_mean(float(row["clash25"]) for row in selected),
            }
        )

    metrics = [
        "validity",
        "completion",
        "steric_yield",
        "joint_feasible_yield",
        "qed_attempt_weighted",
        "qed_valid",
        "bond_error",
        "minpl",
        "clash25",
    ]
    rng = random.Random(BOOTSTRAP_SEED)
    summary = []
    for metric in metrics:
        values = [row[metric] for row in groups if math.isfinite(row[metric])]
        boot = sorted(
            statistics.mean(values[rng.randrange(len(values))] for _ in values)
            for _ in range(BOOTSTRAPS)
        )
        summary.append(
            {
                "method": args.method,
                "metric": metric,
                "mean": statistics.mean(values),
                "ci_low": boot[250],
                "ci_high": boot[9750],
            }
        )

    prefix = str(args.output_prefix)
    write_csv(Path(prefix + "_group_metrics.csv"), groups)
    write_csv(Path(prefix + "_summary.csv"), summary)
    print("metric,mean,ci_low,ci_high")
    for row in summary:
        print(
            f"{row['metric']},{row['mean']:.6f},{row['ci_low']:.6f},{row['ci_high']:.6f}"
        )
    print(f"EXTERNAL_SUMMARY_PASS method={args.method} rows={len(rows)} groups={len(groups)}")


if __name__ == "__main__":
    main()
