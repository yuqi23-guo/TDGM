from __future__ import annotations

import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path("/root/autodl-tmp/TDGM_v2_work")
BENCH = ROOT / "experiments/v2/benchmark_2026"
ALIASES = [row["alias"] for row in csv.DictReader((BENCH / "manifest_20261210.tsv").open(), delimiter="\t")]
SEEDS = (2021, 2022, 2023)
CANDIDATES = range(6)
BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 20261210


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def normalize(row, method, alias_key="pocket", candidate_key="candidate"):
    valid = int(number(row.get("valid", 0)) == 1)
    minpl = number(row.get("minpl"))
    bond = number(row.get("bond"))
    qed = number(row.get("qed"))
    clash = number(row.get("clash", row.get("clash25")))
    steric = int(valid and math.isfinite(minpl) and minpl >= 2.0)
    joint = int(steric and math.isfinite(bond) and bond <= 0.10)
    return {
        "method": method,
        "alias": row[alias_key],
        "seed": int(row["seed"]),
        "attempt": int(row[candidate_key]),
        "status": "ok",
        "valid": valid,
        "qed": qed,
        "bond": bond,
        "minpl": minpl,
        "clash25": clash,
        "steric": steric,
        "joint": joint,
    }


rows = []

factorial = json.load((ROOT / "experiments/v2/factorial_metrics_20261208.json").open())
arm_names = {
    "T7_uniform_raw": "TDGM-uniform-raw",
    "T1_eq": "TDGM-uniform-projected",
    "T6_late_raw": "TDGM-late-raw",
    "T4_late": "TDGM",
}
for row in factorial:
    rows.append(normalize(row, arm_names[row["arm"]]))

for row in json.load((ROOT / "experiments/v2/pmdm_metrics.json").open()):
    rows.append(normalize(row, "PMDM", candidate_key="cand"))

with (Path("/root/autodl-tmp/diffsbdd_stage1") / "diffsbdd_stage1_metrics.csv").open() as handle:
    for row in csv.DictReader(handle):
        rows.append(normalize(row, "DiffSBDD", alias_key="alias", candidate_key="cand"))

molpilot_groups = defaultdict(list)
with (Path("/root/autodl-tmp/molpilot") / "molpilot_stage1_metrics.csv").open() as handle:
    for row in csv.DictReader(handle):
        molpilot_groups[(row["alias"], int(row["seed"]))].append(row)
for (alias, seed), selected in molpilot_groups.items():
    for candidate, row in enumerate(sorted(selected, key=lambda value: value["sdf"])[0:6]):
        row = {**row, "candidate": candidate, "seed": seed}
        rows.append(normalize(row, "MolPilot", alias_key="alias"))

methods = [
    "PMDM",
    "MolPilot",
    "DiffSBDD",
    "TDGM-uniform-raw",
    "TDGM-uniform-projected",
    "TDGM-late-raw",
    "TDGM",
]
index = {}
for row in rows:
    key = (row["method"], row["alias"], row["seed"], row["attempt"])
    if key in index:
        raise RuntimeError(f"duplicate attempt key: {key}")
    index[key] = row

attempts = []
for method in methods:
    for alias in ALIASES:
        for seed in SEEDS:
            for candidate in CANDIDATES:
                key = (method, alias, seed, candidate)
                if key in index:
                    attempts.append(index[key])
                else:
                    attempts.append({
                        "method": method,
                        "alias": alias,
                        "seed": seed,
                        "attempt": candidate,
                        "status": "missing_output",
                        "valid": 0,
                        "qed": math.nan,
                        "bond": math.nan,
                        "minpl": math.nan,
                        "clash25": math.nan,
                        "steric": 0,
                        "joint": 0,
                    })

for method in methods:
    count = sum(row["method"] == method for row in attempts)
    assert count == 432, f"{method}: expected 432 rows, got {count}"


def finite_mean(values):
    values = [float(value) for value in values if math.isfinite(float(value))]
    return statistics.mean(values) if values else math.nan


groups = []
for method in methods:
    for alias in ALIASES:
        selected = [row for row in attempts if row["method"] == method and row["alias"] == alias]
        completions = []
        for seed in SEEDS:
            seed_rows = [row for row in selected if row["seed"] == seed]
            completions.append(int(sum(row["valid"] for row in seed_rows) >= 3))
        groups.append({
            "method": method,
            "alias": alias,
            "attempts": 18,
            "validity": statistics.mean(row["valid"] for row in selected),
            "completion": statistics.mean(completions),
            "steric_yield": statistics.mean(row["steric"] for row in selected),
            "joint_feasible_yield": statistics.mean(row["joint"] for row in selected),
            "qed_attempt_weighted": sum(row["qed"] for row in selected if math.isfinite(row["qed"])) / 18,
            "qed_valid": finite_mean(row["qed"] for row in selected),
            "bond_error": finite_mean(row["bond"] for row in selected),
            "minpl": finite_mean(row["minpl"] for row in selected),
            "clash25": finite_mean(row["clash25"] for row in selected),
        })

metric_names = [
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
for method in methods:
    method_groups = [row for row in groups if row["method"] == method]
    for metric in metric_names:
        values = [row[metric] for row in method_groups]
        mean = finite_mean(values)
        finite = [value for value in values if math.isfinite(value)]
        boot = sorted(statistics.mean(finite[rng.randrange(len(finite))] for _ in finite) for _ in range(BOOTSTRAPS))
        summary.append({"method": method, "metric": metric, "mean": mean, "ci_low": boot[250], "ci_high": boot[9750]})


def write_csv(path, records):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


write_csv(BENCH / "common_protocol_2026_attempts.csv", attempts)
write_csv(BENCH / "common_protocol_2026_group_metrics.csv", groups)
write_csv(BENCH / "common_protocol_2026_summary.csv", summary)

expected = {
    "PMDM": (0.567, 0.255, 0.201, 0.135, 0.136),
    "MolPilot": (0.778, 0.778, 0.778, 0.378, 0.041),
    "DiffSBDD": (0.947, 0.815, 0.525, 0.453, 0.101),
    "TDGM": (0.743, 0.433, 0.301, 0.259, 0.153),
}
for method, target in expected.items():
    found = tuple(next(row["mean"] for row in summary if row["method"] == method and row["metric"] == metric) for metric in ("validity", "steric_yield", "joint_feasible_yield", "qed_attempt_weighted", "bond_error"))
    assert all(abs(a - b) <= 0.002 for a, b in zip(found, target)), (method, found, target)

wide = {method: {row["metric"]: row["mean"] for row in summary if row["method"] == method} for method in methods}
print("method,validity,completion,steric,joint,qed_aw,bond,minpl,clash25")
for method in methods:
    value = wide[method]
    print(
        f"{method},{value['validity']:.3f},{value['completion']:.3f},{value['steric_yield']:.3f},"
        f"{value['joint_feasible_yield']:.3f},{value['qed_attempt_weighted']:.3f},"
        f"{value['bond_error']:.3f},{value['minpl']:.3f},{value['clash25']:.3f}"
    )
print(f"COMMON_TABLE_PASS methods={len(methods)} attempts={len(attempts)} groups={len(groups)}")
