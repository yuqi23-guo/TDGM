from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
from pathlib import Path


METRICS = (
    "validity",
    "completion",
    "steric_yield",
    "joint_feasible_yield",
    "qed_attempt_weighted",
    "qed_valid",
    "bond_error",
    "minpl",
    "clash25",
)
LOWER_IS_BETTER = {"bond_error", "clash25"}
BOOTSTRAPS = 10_000
SEED = 20261210


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tdgm_groups", type=Path)
    parser.add_argument("external_groups", type=Path)
    parser.add_argument("--external-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    tdgm_rows = [
        row
        for row in csv.DictReader(args.tdgm_groups.open())
        if row["method"] == "TDGM"
    ]
    external_rows = list(csv.DictReader(args.external_groups.open()))
    tdgm = {row["alias"]: row for row in tdgm_rows}
    external = {row["alias"]: row for row in external_rows}
    if set(tdgm) != set(external) or len(tdgm) != 24:
        raise RuntimeError(
            f"paired groups mismatch tdgm={len(tdgm)} external={len(external)}"
        )

    rng = random.Random(SEED)
    output = []
    aliases = sorted(tdgm)
    for metric in METRICS:
        pairs = [
            (float(tdgm[alias][metric]), float(external[alias][metric]))
            for alias in aliases
        ]
        pairs = [(a, b) for a, b in pairs if math.isfinite(a) and math.isfinite(b)]
        differences = [a - b for a, b in pairs]
        boot = []
        for _ in range(BOOTSTRAPS):
            selected = [differences[rng.randrange(len(differences))] for _ in differences]
            boot.append(statistics.mean(selected))
        boot.sort()
        raw_difference = statistics.mean(differences)
        favorable = -raw_difference if metric in LOWER_IS_BETTER else raw_difference
        output.append(
            {
                "comparison": f"TDGM - {args.external_name}",
                "metric": metric,
                "tdgm_mean": statistics.mean(a for a, _ in pairs),
                "external_mean": statistics.mean(b for _, b in pairs),
                "raw_difference": raw_difference,
                "ci_low": boot[250],
                "ci_high": boot[9750],
                "tdgm_favorable_difference": favorable,
                "paired_groups": len(pairs),
            }
        )

    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print("metric,tdgm,external,difference,ci_low,ci_high")
    for row in output:
        print(
            f"{row['metric']},{row['tdgm_mean']:.6f},{row['external_mean']:.6f},"
            f"{row['raw_difference']:.6f},{row['ci_low']:.6f},{row['ci_high']:.6f}"
        )
    print(f"PAIRED_COMPARISON_PASS groups={len(aliases)}")


if __name__ == "__main__":
    main()
