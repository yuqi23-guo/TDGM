"""Reconstruct and analyse the pre-specified TDGM 2x2 factorial experiment.

This script is intentionally fail-closed.  It keeps the frozen stage-1 files
read-only, reconstructs the newly generated uniform/raw arm from its candidate
dump, verifies the three previously reported arms against the frozen metrics,
and writes new dated outputs.
"""

from __future__ import annotations

import csv
import glob
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import QED


ROOT = Path("/root/autodl-tmp/TDGM_v2_work")
OUT = ROOT / "experiments/v2"
FROZEN_CANDIDATES = ROOT / "cand_stage1"
NEW_CANDIDATES = ROOT / "cand_stage1_t7_20261208"
MANIFEST = OUT / "pockets_stage1.tsv"
FROZEN_METRICS = OUT / "stage1_metrics.json"
STATUS_FROZEN = OUT / "status_stage1.csv"
STATUS_NEW = OUT / "status_20261208_uniform_raw_full_v2.csv"
ARMS = ["T1_eq", "T7_uniform_raw", "T4_late", "T6_late_raw"]
ARM_LABELS = {
    "T1_eq": "Uniform projected",
    "T7_uniform_raw": "Uniform raw",
    "T4_late": "Late projected",
    "T6_late_raw": "Late raw",
}
BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 20261208
EXPECTED_GROUPS = 24
EXPECTED_SEEDS = 3
EXPECTED_CANDIDATES = 6
EXPECTED_ATTEMPTS = EXPECTED_GROUPS * EXPECTED_SEEDS * EXPECTED_CANDIDATES

sys.path.insert(0, str(ROOT))
from utils.reconstruct import reconstruct_from_generated  # noqa: E402


def ideal_bond_length(bond: Chem.Bond) -> float:
    a = bond.GetBeginAtom().GetSymbol()
    b = bond.GetEndAtom().GetSymbol()
    pair = tuple(sorted((a, b)))
    order = bond.GetBondTypeAsDouble()
    if order == 1.5:
        return 1.39
    if order == 3.0:
        return 1.16 if "N" in pair else 1.20
    if order == 2.0:
        return {("C", "O"): 1.23, ("C", "N"): 1.28, ("C", "C"): 1.34}.get(pair, 1.30)
    return {
        ("C", "C"): 1.54,
        ("C", "N"): 1.47,
        ("C", "O"): 1.43,
        ("C", "S"): 1.82,
        ("C", "F"): 1.35,
        ("C", "Cl"): 1.79,
    }.get(pair, 1.50)


def load_protein(path: str) -> np.ndarray:
    coords = []
    with open(path) as handle:
        for line in handle:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            if line[76:78].strip() == "H":
                continue
            coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    if not coords:
        raise RuntimeError(f"No heavy protein atoms parsed from {path}")
    return np.asarray(coords, dtype=float)


def candidate_index() -> dict[str, list[tuple[int, str]]]:
    grouped: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for directory in (FROZEN_CANDIDATES, NEW_CANDIDATES):
        for path in glob.glob(str(directory / "*.npz")):
            parts = os.path.basename(path)[:-4].split("__")
            if len(parts) != 3:
                continue
            tag = parts[1]
            if not any(tag.startswith(arm + "_") for arm in ARMS):
                continue
            grouped[tag].append((int(parts[2]), path))
    for tag in grouped:
        grouped[tag].sort()
    return grouped


def parse_tag(tag: str) -> tuple[str, str, int]:
    arm = next((value for value in ARMS if tag.startswith(value + "_")), None)
    if arm is None:
        raise ValueError(f"Unrecognized arm in tag: {tag}")
    pocket, seed_text = tag[len(arm) + 1 :].rsplit("_s", 1)
    return arm, pocket, int(seed_text)


def evaluate_candidates() -> list[dict]:
    manifest = {row["alias"]: row for row in csv.DictReader(open(MANIFEST), delimiter="\t")}
    if len(manifest) != EXPECTED_GROUPS:
        raise RuntimeError(f"Expected {EXPECTED_GROUPS} groups, found {len(manifest)}")
    groups = candidate_index()
    expected_jobs = len(ARMS) * EXPECTED_GROUPS * EXPECTED_SEEDS
    if len(groups) != expected_jobs:
        counts = {arm: sum(tag.startswith(arm + "_") for tag in groups) for arm in ARMS}
        raise RuntimeError(f"Expected {expected_jobs} jobs; found {len(groups)} with counts {counts}")

    rows: list[dict] = []
    protein_cache: dict[str, np.ndarray] = {}
    for tag in sorted(groups):
        arm, pocket, seed = parse_tag(tag)
        files = groups[tag]
        if len(files) < EXPECTED_CANDIDATES:
            raise RuntimeError(f"{tag}: expected at least {EXPECTED_CANDIDATES} candidate dumps, found {len(files)}")
        if pocket not in manifest:
            raise RuntimeError(f"{tag}: pocket absent from manifest")
        if pocket not in protein_cache:
            protein_cache[pocket] = load_protein(manifest[pocket]["pocket_pdb"])
        protein = protein_cache[pocket]
        # The sampler may dump retry states after an invalid reconstruction.
        # The frozen Stage1 evaluator defines the requested ledger as the first
        # six numbered dumps, so retries are retained on disk but not promoted
        # to additional requested attempts.
        for candidate, (_, path) in enumerate(files[:EXPECTED_CANDIDATES]):
            os.environ["TDGM_KEEP_CHARGES"] = "1"
            os.environ["TDGM_VALENCE_PERCEPTION"] = "0"
            data = np.load(path)
            pos = torch.tensor(data["pos"], dtype=torch.float32)
            atomic_numbers = torch.tensor(data["atomic_numbers"], dtype=torch.long)
            indicators = torch.tensor(data["indicators"], dtype=torch.long)
            try:
                molecule = reconstruct_from_generated(pos, atomic_numbers, indicators)
            except Exception:
                molecule = None
            valid = 0
            qed = float("nan")
            bond_error = float("nan")
            if molecule is not None:
                try:
                    Chem.SanitizeMol(molecule)
                    valid = 1
                except Exception:
                    valid = 0
            if valid:
                try:
                    qed = float(QED.qed(Chem.RemoveHs(molecule)))
                except Exception:
                    pass
                try:
                    heavy = Chem.RemoveHs(molecule)
                    coords = heavy.GetConformer().GetPositions()
                    observed = [
                        np.linalg.norm(coords[b.GetBeginAtomIdx()] - coords[b.GetEndAtomIdx()])
                        for b in heavy.GetBonds()
                    ]
                    target = [ideal_bond_length(b) for b in heavy.GetBonds()]
                    bond_error = float(np.mean(np.abs(np.asarray(observed) - np.asarray(target))))
                except Exception:
                    pass

            xyz = np.asarray(data["pos"], dtype=float)
            distances = np.linalg.norm(xyz[:, None, :] - protein[None, :, :], axis=-1)
            minimum = float(distances.min())
            mean_minimum = float(distances.min(axis=1).mean())
            clash25 = float((distances.min(axis=1) < 2.5).mean())
            rows.append(
                {
                    "tag": tag,
                    "arm": arm,
                    "pocket": pocket,
                    "seed": seed,
                    "candidate": candidate,
                    "valid": valid,
                    "qed": qed,
                    "bond": bond_error,
                    "minpl": minimum,
                    "meanmin": mean_minimum,
                    "clash": clash25,
                    "steric": int(valid and minimum >= 2.0),
                    "joint": int(valid and minimum >= 2.0 and math.isfinite(bond_error) and bond_error <= 0.10),
                }
            )

    for arm in ARMS:
        count = sum(row["arm"] == arm for row in rows)
        if count != EXPECTED_ATTEMPTS:
            raise RuntimeError(f"{arm}: expected {EXPECTED_ATTEMPTS} attempts, found {count}")
    return rows


def nanmean(values) -> float:
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return statistics.mean(finite) if finite else float("nan")


def group_metrics(rows: list[dict]) -> list[dict]:
    output = []
    pockets = sorted({row["pocket"] for row in rows})
    for arm in ARMS:
        for pocket in pockets:
            selected = [row for row in rows if row["arm"] == arm and row["pocket"] == pocket]
            if len(selected) != EXPECTED_SEEDS * EXPECTED_CANDIDATES:
                raise RuntimeError(f"{arm}/{pocket}: incomplete attempt ledger")
            completions = []
            for seed in sorted({row["seed"] for row in selected}):
                seed_rows = [row for row in selected if row["seed"] == seed]
                completions.append(int(sum(row["valid"] for row in seed_rows) >= 3))
            output.append(
                {
                    "arm": arm,
                    "pocket": pocket,
                    "attempts": len(selected),
                    "n_valid": sum(row["valid"] for row in selected),
                    "valid": statistics.mean(row["valid"] for row in selected),
                    "completion": statistics.mean(completions),
                    "steric": statistics.mean(row["steric"] for row in selected),
                    "joint": statistics.mean(row["joint"] for row in selected),
                    "minpl": statistics.mean(row["minpl"] for row in selected),
                    "clash": statistics.mean(row["clash"] for row in selected),
                    "bond": nanmean(row["bond"] for row in selected if row["valid"]),
                    "qed": nanmean(row["qed"] for row in selected if row["valid"]),
                    "qed_yield": sum(row["qed"] for row in selected if row["valid"] and math.isfinite(row["qed"])) / len(selected),
                }
            )
    return output


def verify_frozen(rows: list[dict]) -> None:
    frozen = json.load(open(FROZEN_METRICS))
    metrics = ["valid", "steric", "joint", "minpl", "clash"]
    for arm in ["T1_eq", "T4_late", "T6_late_raw"]:
        current = [row for row in rows if row["arm"] == arm]
        reference = [row for row in frozen if row["arm"] == arm]
        if len(current) != len(reference) or len(reference) != EXPECTED_ATTEMPTS:
            raise RuntimeError(f"Frozen arm size mismatch for {arm}")
        for metric in metrics:
            a = nanmean(row[metric] for row in current)
            b = nanmean(row[metric] for row in reference)
            if abs(a - b) > 1e-10:
                raise RuntimeError(f"Frozen verification failed: {arm}/{metric}: {a} != {b}")
        for metric in ["bond", "qed"]:
            a = nanmean(row[metric] for row in current if row["valid"])
            b = nanmean(row[metric] for row in reference if row["valid"])
            if abs(a - b) > 1e-10:
                raise RuntimeError(f"Frozen verification failed: {arm}/{metric}: {a} != {b}")


def bootstrap_interval(values: list[float], rng: random.Random) -> tuple[float, float, float]:
    estimate = statistics.mean(values)
    n = len(values)
    samples = sorted(statistics.mean(values[rng.randrange(n)] for _ in range(n)) for _ in range(BOOTSTRAPS))
    return estimate, samples[int(0.025 * BOOTSTRAPS)], samples[int(0.975 * BOOTSTRAPS)]


def sign_flip_p(values: list[float], rng: random.Random, permutations: int = 50_000) -> float:
    observed = abs(statistics.mean(values))
    hits = 0
    for _ in range(permutations):
        candidate = abs(statistics.mean(value if rng.random() < 0.5 else -value for value in values))
        hits += candidate >= observed - 1e-15
    return (hits + 1) / (permutations + 1)


def bh_adjust(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    adjusted = [1.0] * len(p_values)
    running = 1.0
    m = len(p_values)
    for rank_from_end, index in enumerate(reversed(order), 1):
        rank = m - rank_from_end + 1
        running = min(running, p_values[index] * m / rank)
        adjusted[index] = min(1.0, running)
    return adjusted


def factorial_contrasts(groups: list[dict]) -> list[dict]:
    by = {(row["arm"], row["pocket"]): row for row in groups}
    pockets = sorted({row["pocket"] for row in groups})
    metrics = ["valid", "completion", "steric", "joint", "minpl", "clash", "bond", "qed", "qed_yield"]
    output = []
    rng = random.Random(BOOTSTRAP_SEED)
    definitions = {
        "late_minus_uniform_projected": lambda p, k: by[("T4_late", p)][k] - by[("T1_eq", p)][k],
        "projected_minus_raw_late": lambda p, k: by[("T4_late", p)][k] - by[("T6_late_raw", p)][k],
        "schedule_main_effect": lambda p, k: 0.5
        * (
            by[("T4_late", p)][k]
            - by[("T1_eq", p)][k]
            + by[("T6_late_raw", p)][k]
            - by[("T7_uniform_raw", p)][k]
        ),
        "projection_main_effect": lambda p, k: 0.5
        * (
            by[("T1_eq", p)][k]
            - by[("T7_uniform_raw", p)][k]
            + by[("T4_late", p)][k]
            - by[("T6_late_raw", p)][k]
        ),
        "schedule_by_projection_interaction": lambda p, k: (
            by[("T4_late", p)][k]
            - by[("T1_eq", p)][k]
            - by[("T6_late_raw", p)][k]
            + by[("T7_uniform_raw", p)][k]
        ),
    }
    for contrast, function in definitions.items():
        start = len(output)
        for metric in metrics:
            values = [float(function(pocket, metric)) for pocket in pockets]
            if any(not math.isfinite(value) for value in values):
                raise RuntimeError(f"Non-finite group contrast for {contrast}/{metric}")
            estimate, lower, upper = bootstrap_interval(values, rng)
            output.append(
                {
                    "contrast": contrast,
                    "metric": metric,
                    "estimate": estimate,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "positive_groups": sum(value > 0 for value in values),
                    "negative_groups": sum(value < 0 for value in values),
                    "p_signflip": sign_flip_p(values, rng),
                }
            )
        adjusted = bh_adjust([row["p_signflip"] for row in output[start:]])
        for row, value in zip(output[start:], adjusted):
            row["p_fdr_bh"] = value
    return output


def select_diagnostic_file(tag: str, filename: str) -> Path:
    matches = [Path(path) for path in glob.glob(str(ROOT / f"custom_pdb/generalizedresult_*_{tag}/{filename}"))]
    if not matches:
        raise RuntimeError(f"No {filename} found for {tag}")
    if filename == "v2_diag.jsonl":
        paired = [path for path in matches if path.with_name("v2_diag_steps.jsonl").exists()]
        if paired:
            matches = paired
    # A tag can have an earlier smoke or interrupted rerun.  The dated full run
    # is the latest invocation; requested attempts are selected below by record
    # number rather than by preferring a file that happens to contain six lines.
    return max(matches, key=lambda path: path.stat().st_mtime)


def telemetry(groups: list[dict]) -> list[dict]:
    pockets = sorted({row["pocket"] for row in groups})
    records: list[dict] = []
    for arm in ARMS:
        for pocket in pockets:
            attempt_records = []
            step_records = []
            for seed in (2021, 2022, 2023):
                tag = f"{arm}_{pocket}_s{seed}"
                summary_path = select_diagnostic_file(tag, "v2_diag.jsonl")
                summaries = [json.loads(line) for line in open(summary_path)]
                if len(summaries) < EXPECTED_CANDIDATES:
                    raise RuntimeError(f"{tag}: incomplete diagnostic summary ({len(summaries)})")
                selected_summaries = summaries[:EXPECTED_CANDIDATES]
                steps_path = summary_path.with_name("v2_diag_steps.jsonl")
                if not steps_path.exists():
                    raise RuntimeError(f"No step diagnostics paired with {summary_path}")
                all_steps = [json.loads(line) for line in open(steps_path)]
                requested_step_count = sum(int(row["n_steps"]) for row in selected_summaries)
                if len(all_steps) < requested_step_count:
                    raise RuntimeError(
                        f"{tag}: incomplete step diagnostics ({len(all_steps)} < {requested_step_count})"
                    )
                attempt_records.extend(selected_summaries)
                step_records.extend(all_steps[:requested_step_count])
            if len(attempt_records) != EXPECTED_SEEDS * EXPECTED_CANDIDATES:
                raise RuntimeError(f"{arm}/{pocket}: incomplete diagnostic attempts ({len(attempt_records)})")
            dose_raw = [row["sum_raw_norm"] for row in attempt_records]
            dose_safe = [row["sum_safe_norm"] for row in attempt_records]
            records.append(
                {
                    "arm": arm,
                    "pocket": pocket,
                    "attempts": len(attempt_records),
                    "step_records": len(step_records),
                    "raw_dose": statistics.mean(dose_raw),
                    "applied_dose": statistics.mean(dose_safe),
                    "dose_retention": sum(dose_safe) / max(sum(dose_raw), 1e-12),
                    "conflict_rate": statistics.mean(row["conflict_rate"] for row in attempt_records),
                    "raw_cosine": statistics.mean(row["mean_raw_cos"] for row in attempt_records),
                    "safe_cosine": statistics.mean(row["mean_safe_cos"] for row in attempt_records),
                    "clipping_rate": statistics.mean(float(row["safe_norm"] >= 3.0 - 1e-7) for row in step_records),
                    "max_step_norm": max(float(row["safe_norm"]) for row in step_records),
                }
            )
    return records


def telemetry_contrasts(rows: list[dict]) -> list[dict]:
    by = {(row["arm"], row["pocket"]): row for row in rows}
    pockets = sorted({row["pocket"] for row in rows})
    rng = random.Random(BOOTSTRAP_SEED + 1)
    definitions = {
        "late_projected_minus_uniform_projected": ("T4_late", "T1_eq"),
        "late_raw_minus_uniform_raw": ("T6_late_raw", "T7_uniform_raw"),
        "projected_minus_raw_late": ("T4_late", "T6_late_raw"),
        "projected_minus_raw_uniform": ("T1_eq", "T7_uniform_raw"),
    }
    output = []
    for contrast, (left, right) in definitions.items():
        for metric in ["raw_dose", "applied_dose", "dose_retention", "conflict_rate", "raw_cosine", "safe_cosine"]:
            values = [by[(left, pocket)][metric] - by[(right, pocket)][metric] for pocket in pockets]
            estimate, lower, upper = bootstrap_interval(values, rng)
            output.append(
                {
                    "contrast": contrast,
                    "metric": metric,
                    "estimate": estimate,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "positive_groups": sum(value > 0 for value in values),
                    "negative_groups": sum(value < 0 for value in values),
                }
            )
    return output


def runtime_summary() -> list[dict]:
    rows = list(csv.DictReader(open(STATUS_FROZEN))) + list(csv.DictReader(open(STATUS_NEW)))
    output = []
    for arm in ["T0_prior"] + ARMS:
        selected = [row for row in rows if row["arm"] == arm]
        if len(selected) != EXPECTED_GROUPS * EXPECTED_SEEDS:
            raise RuntimeError(f"{arm}: expected 72 runtime jobs, found {len(selected)}")
        seconds = [float(row["sec"]) for row in selected]
        output.append(
            {
                "arm": arm,
                "jobs": len(selected),
                "ok_or_skip": sum(row["status"] in ("ok", "skip") for row in selected),
                "mean_seconds_per_six_attempt_job": statistics.mean(seconds),
                "median_seconds_per_six_attempt_job": statistics.median(seconds),
                "mean_seconds_per_requested_attempt": statistics.mean(seconds) / EXPECTED_CANDIDATES,
            }
        )
    return output


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cell_mean(groups: list[dict], arm: str, metric: str) -> float:
    return statistics.mean(row[metric] for row in groups if row["arm"] == arm)


def make_figure(groups: list[dict], telemetry_rows: list[dict]) -> None:
    colors = {"projected": "#0072B2", "raw": "#D55E00"}
    markers = {"projected": "o", "raw": "s"}
    schedule_positions = np.array([0.0, 1.0])
    figure, axes = plt.subplots(2, 4, figsize=(12.2, 6.6), dpi=300)
    metrics = [
        ("steric", "Steric yield", (0.0, 0.72)),
        ("joint", "Joint-feasible yield", (0.0, 0.55)),
        ("minpl", "minPL (Å)", (1.2, 2.5)),
        ("bond", "Bond error (Å)", (0.08, 0.23)),
    ]
    pockets = sorted({row["pocket"] for row in groups})
    lookup = {(row["arm"], row["pocket"]): row for row in groups}
    for panel, (axis, (metric, title, limits)) in enumerate(zip(axes[0], metrics)):
        for direction, uniform_arm, late_arm in [
            ("projected", "T1_eq", "T4_late"),
            ("raw", "T7_uniform_raw", "T6_late_raw"),
        ]:
            values = np.asarray(
                [[lookup[(uniform_arm, pocket)][metric], lookup[(late_arm, pocket)][metric]] for pocket in pockets]
            )
            for row in values:
                axis.plot(schedule_positions, row, color=colors[direction], alpha=0.10, linewidth=0.55)
            means = values.mean(axis=0)
            rng = np.random.default_rng(BOOTSTRAP_SEED + panel + (0 if direction == "projected" else 100))
            boot = np.asarray(
                [values[rng.integers(0, len(values), len(values))].mean(axis=0) for _ in range(BOOTSTRAPS)]
            )
            lower, upper = np.percentile(boot, [2.5, 97.5], axis=0)
            axis.errorbar(
                schedule_positions + (-0.025 if direction == "projected" else 0.025),
                means,
                yerr=[means - lower, upper - means],
                color=colors[direction],
                marker=markers[direction],
                linewidth=1.8,
                capsize=3,
                label=direction.capitalize(),
                zorder=5,
            )
        axis.set_xticks(schedule_positions, ["Uniform", "Late"])
        axis.set_ylim(*limits)
        axis.set_title(title, fontsize=9.5)
        axis.text(-0.16, 1.04, chr(ord("A") + panel), transform=axis.transAxes, fontweight="bold", fontsize=11)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=8)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")

    tele_lookup = {(row["arm"], row["pocket"]): row for row in telemetry_rows}
    arm_order = ["T7_uniform_raw", "T1_eq", "T6_late_raw", "T4_late"]
    arm_short = ["U-raw", "U-proj", "L-raw", "L-proj"]
    tele_specs = [
        ("applied_dose", "Applied correction dose", None),
        ("conflict_rate", "Conflict fraction", (0.0, 1.0)),
        ("safe_cosine", "Cosine after filtering", (-1.0, 1.0)),
        ("dose_retention", "Retained correction norm", (0.0, 1.08)),
    ]
    for panel, (axis, (metric, title, limits)) in enumerate(zip(axes[1], tele_specs), start=4):
        for index, arm in enumerate(arm_order):
            values = np.asarray([tele_lookup[(arm, pocket)][metric] for pocket in pockets], dtype=float)
            jitter = np.linspace(-0.12, 0.12, len(values))
            color = colors["projected"] if "T1" in arm or "T4" in arm else colors["raw"]
            marker = markers["projected"] if "T1" in arm or "T4" in arm else markers["raw"]
            axis.scatter(np.full(len(values), index) + jitter, values, s=9, alpha=0.35, color=color, marker=marker)
            rng = np.random.default_rng(BOOTSTRAP_SEED + panel * 17 + index)
            means = np.asarray([values[rng.integers(0, len(values), len(values))].mean() for _ in range(BOOTSTRAPS)])
            estimate = values.mean()
            lower, upper = np.percentile(means, [2.5, 97.5])
            axis.errorbar(index, estimate, yerr=[[estimate - lower], [upper - estimate]], fmt=marker, color=color, capsize=3)
        axis.set_xticks(range(4), arm_short, rotation=25, ha="right")
        if limits:
            axis.set_ylim(*limits)
        axis.set_title(title, fontsize=9.5)
        axis.text(-0.16, 1.04, chr(ord("A") + panel), transform=axis.transAxes, fontweight="bold", fontsize=11)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=8)
        if metric == "safe_cosine":
            axis.axhline(0, color="#666666", linewidth=0.7, linestyle="--")

    # The article caption supplies the overall title.  Omitting a second title
    # inside the artwork preserves panel height and prevents top-edge clipping
    # after the figure is scaled to the journal's two-column width.
    figure.tight_layout(pad=0.6, h_pad=1.0, w_pad=0.8)
    figure.savefig(
        OUT / "TDGM_factorial_telemetry_20261208.pdf",
        bbox_inches="tight",
        pad_inches=0.03,
    )
    figure.savefig(
        OUT / "TDGM_factorial_telemetry_20261208.png",
        dpi=400,
        bbox_inches="tight",
        pad_inches=0.03,
    )
    plt.close(figure)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    for required in [FROZEN_CANDIDATES, NEW_CANDIDATES, MANIFEST, FROZEN_METRICS, STATUS_FROZEN, STATUS_NEW]:
        if not required.exists():
            raise FileNotFoundError(required)
    rows = evaluate_candidates()
    verify_frozen(rows)
    groups = group_metrics(rows)
    contrasts = factorial_contrasts(groups)
    telemetry_rows = telemetry(groups)
    telemetry_effects = telemetry_contrasts(telemetry_rows)
    runtimes = runtime_summary()

    raw_path = OUT / "factorial_metrics_20261208.json"
    json.dump(rows, open(raw_path, "w"), indent=2, allow_nan=True)
    outputs = [raw_path]
    for name, values in [
        ("factorial_group_metrics_20261208.csv", groups),
        ("factorial_contrasts_20261208.csv", contrasts),
        ("telemetry_group_metrics_20261208.csv", telemetry_rows),
        ("telemetry_contrasts_20261208.csv", telemetry_effects),
        ("runtime_summary_20261208.csv", runtimes),
    ]:
        path = OUT / name
        write_csv(path, values)
        outputs.append(path)
    make_figure(groups, telemetry_rows)
    outputs.extend([OUT / "TDGM_factorial_telemetry_20261208.pdf", OUT / "TDGM_factorial_telemetry_20261208.png"])

    manifest_path = OUT / "factorial_outputs_sha256_20261208.txt"
    with open(manifest_path, "w") as handle:
        for path in outputs:
            handle.write(f"{sha256(path)}  {path.relative_to(ROOT)}\n")

    print("FROZEN VERIFICATION: PASS")
    print("attempt rows", len(rows), "group rows", len(groups))
    for arm in ARMS:
        selected = [row for row in groups if row["arm"] == arm]
        print(
            arm,
            "valid=%.3f steric=%.3f joint=%.3f minpl=%.3f bond=%.3f"
            % tuple(statistics.mean(row[key] for row in selected) for key in ["valid", "steric", "joint", "minpl", "bond"]),
        )
    for row in contrasts:
        if row["metric"] in ("steric", "joint", "minpl", "bond"):
            print(
                row["contrast"],
                row["metric"],
                "%+.4f [%+.4f, %+.4f]" % (row["estimate"], row["ci_lower"], row["ci_upper"]),
            )
    print("outputs", manifest_path)


if __name__ == "__main__":
    main()
