from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path("/root/autodl-tmp/TDGM_v2_work")
MANIFEST = ROOT / "experiments/v2/benchmark_2026/manifest_20261210.tsv"
SEEDS = (2021, 2022, 2023)
ATTEMPTS_PER_JOB = 6


rows = list(csv.DictReader(MANIFEST.open(), delimiter="\t"))
assert len(rows) == 24, f"expected 24 groups, found {len(rows)}"
aliases = [row["alias"] for row in rows]
assert len(set(aliases)) == len(aliases), "duplicate aliases in frozen manifest"
required = {"alias", "group", "pdb", "pocket_pdb", "ligand_sdf", "cx", "cy", "cz"}
assert required.issubset(rows[0]), f"missing columns: {sorted(required - set(rows[0]))}"
for row in rows:
    pocket = Path(row["pocket_pdb"])
    ligand = Path(row["ligand_sdf"])
    assert pocket.is_file(), f"missing pocket: {pocket}"
    assert ligand.is_file(), f"missing reference ligand: {ligand}"
    for key in ("cx", "cy", "cz"):
        float(row[key])

attempts = len(rows) * len(SEEDS) * ATTEMPTS_PER_JOB
assert attempts == 432
print(f"MANIFEST_PASS groups={len(rows)} attempts_per_method={attempts}")
