from __future__ import annotations

import csv
import glob
import json
import math
import os
from pathlib import Path

from evaluate_common_20261210 import evaluate_npz, load_protein


ROOT = Path("/root/autodl-tmp/TDGM_v2_work")
BENCH = ROOT / "experiments/v2/benchmark_2026"
manifest = {row["alias"]: row for row in csv.DictReader((BENCH / "manifest_20261210.tsv").open(), delimiter="\t")}
reference = json.load((ROOT / "experiments/v2/factorial_metrics_20261208.json").open())
index = {}
for directory in (ROOT / "cand_stage1", ROOT / "cand_stage1_t7_20261208"):
    for raw in glob.glob(str(directory / "*.npz")):
        name = os.path.basename(raw)[:-4].split("__")
        if len(name) == 3:
            index[(name[1], int(name[2]))] = raw

protein_cache = {}
metrics = ("valid", "qed", "bond", "minpl", "clash25", "steric", "joint")
for number, row in enumerate(reference, start=1):
    key = (row["tag"], int(row["candidate"]))
    assert key in index, f"missing frozen candidate: {key}"
    if row["pocket"] not in protein_cache:
        protein_cache[row["pocket"]] = load_protein(manifest[row["pocket"]]["pocket_pdb"])
    observed = evaluate_npz(index[key], protein_cache[row["pocket"]])
    expected = {**row, "clash25": row["clash"]}
    for metric in metrics:
        a, b = float(observed[metric]), float(expected[metric])
        if math.isnan(a) and math.isnan(b):
            continue
        assert abs(a - b) <= 1e-10, f"row={number} metric={metric} observed={a} expected={b}"
print(f"FROZEN_REGRESSION_PASS attempts={len(reference)}")

