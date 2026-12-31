#!/usr/bin/env python3
"""Evaluate raw-coordinate and docking outcomes with pocket-level inference."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, Lipinski, QED, rdMolDescriptors

try:
    from rdkit.Chem import RDConfig
    import sys
    sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
    import sascorer
    SA_AVAILABLE = True
except Exception:
    SA_AVAILABLE = False


ROOT = Path(__file__).resolve().parents[2]
EXP = Path(os.environ.get("TDGM_DIRECTION_OUTPUT", ROOT / "outputs/direction_factorial")).expanduser().resolve()
VINA_BIN = os.environ.get("VINA_BIN", "vina")
OBABEL_BIN = os.environ.get("OBABEL_BIN", "obabel")
ARMS = ["atom_prior_only", "full_raw", "full_nearest", "full_mixed_stage"]
PRIMARY_CONTROL = "full_raw"
CONTRASTS = [
    ("atom_prior_only", "full_raw"),
    ("full_nearest", "full_raw"),
    ("full_mixed_stage", "full_raw"),
    ("full_raw", "atom_prior_only"),
    ("full_nearest", "atom_prior_only"),
    ("full_mixed_stage", "atom_prior_only"),
    ("full_mixed_stage", "full_nearest"),
]
THRESHOLDS = [1.2, 1.4, 1.6, 1.7, 1.8]
BOOTSTRAP_SEED = 20260922
BOOTSTRAP_N = 10000


def read_manifest():
    return json.loads((EXP / "run_manifest.json").read_text())


def read_pdb_coords(path: Path):
    coords = []
    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith(("ATOM", "HETATM")) and len(line) >= 54:
            try:
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            except ValueError:
                pass
    return np.asarray(coords, dtype=float)


def load_mol(path: Path, sanitize=True):
    try:
        supplier = Chem.SDMolSupplier(str(path), sanitize=sanitize, removeHs=False)
        return supplier[0] if supplier and supplier[0] is not None else None
    except Exception:
        return None


def lipinski_count(mol, logp):
    return int(sum([
        Lipinski.NumHDonors(mol) <= 5,
        Lipinski.NumHAcceptors(mol) <= 10,
        Descriptors.MolWt(mol) <= 500,
        logp <= 5,
        Lipinski.NumRotatableBonds(mol) <= 10,
    ]))


def mmff_energy(mol):
    try:
        props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
        if props is None:
            return np.nan
        ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=0)
        return float(ff.CalcEnergy()) if ff is not None else np.nan
    except Exception:
        return np.nan


def collect_raw():
    manifest = read_manifest()
    pocket_map = {p["alias"]: ROOT / p["pocket_pdb"] for p in manifest["pockets"]}
    rows = []
    for arm in ARMS:
        for alias, source_pdb in pocket_map.items():
            protein = read_pdb_coords(source_pdb)
            protein_center = protein.mean(axis=0)
            protein_radius = max(float(np.linalg.norm(protein - protein_center, axis=1).mean()), 1.0)
            sdf_paths = sorted((EXP / arm / alias / "generate_ref").glob("*.sdf"))
            for sample_index, sdf_path in enumerate(sdf_paths):
                base = {"arm": arm, "pocket": alias, "sample_index": sample_index, "sdf": sdf_path.name, "path": str(sdf_path)}
                mol = load_mol(sdf_path)
                if mol is None or mol.GetNumConformers() == 0:
                    rows.append({**base, "valid": 0})
                    continue
                coords = np.asarray(mol.GetConformer().GetPositions(), dtype=float)
                logp = float(Descriptors.MolLogP(mol))
                bond_lengths = [float(np.linalg.norm(coords[b.GetBeginAtomIdx()] - coords[b.GetEndAtomIdx()])) for b in mol.GetBonds()]
                bond_mse = float(np.mean((np.asarray(bond_lengths) - 1.5) ** 2)) if bond_lengths else np.nan
                if len(coords) > 1:
                    lig_dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
                    mask = np.triu(np.ones_like(lig_dist, dtype=bool), 1)
                    ligand_clash = float((lig_dist[mask] < 1.2).mean())
                else:
                    ligand_clash = 0.0
                pl_dist = np.linalg.norm(coords[:, None, :] - protein[None, :, :], axis=-1)
                atom_min = pl_dist.min(axis=1)
                contact_soft = 1.0 / (1.0 + np.exp(-(4.5 - pl_dist) / 0.35))
                contact_soft *= 1.0 / (1.0 + np.exp(-(pl_dist - 2.0) / 0.35))
                sa = float(sascorer.calculateScore(mol)) if SA_AVAILABLE else np.nan
                row = {
                    **base,
                    "valid": 1,
                    "smiles": Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True),
                    "QED": float(QED.qed(mol)),
                    "SA_norm": float((10.0 - sa) / 9.0) if np.isfinite(sa) else np.nan,
                    "Lipinski": lipinski_count(mol, logp),
                    "LogP": logp,
                    "MW": float(Descriptors.MolWt(mol)),
                    "bond_mse": bond_mse,
                    "ligand_clash_rate": ligand_clash,
                    "pl_pair_clash_rate_1p8": float((pl_dist < 1.8).mean()),
                    "min_pl_dist": float(pl_dist.min()),
                    "contact_ratio": float(contact_soft.max(axis=1).mean()),
                    "center_dist_norm": float(np.linalg.norm(coords.mean(axis=0) - protein_center) / protein_radius),
                    "mmff94s_energy": mmff_energy(mol),
                }
                for threshold in THRESHOLDS:
                    row[f"atom_penetration_lt_{str(threshold).replace('.', 'p')}"] = float((atom_min < threshold).mean())
                rows.append(row)
    return pd.DataFrame(rows)


def diversity(group):
    mols = [load_mol(Path(p)) for p in group["path"]]
    fps = [rdMolDescriptors.GetMorganFingerprintAsBitVect(Chem.RemoveHs(m), 2, nBits=2048) for m in mols if m is not None]
    if len(fps) < 2:
        return np.nan
    sims = []
    for i in range(1, len(fps)):
        sims.extend(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i]))
    return float(1.0 - np.mean(sims))


def prepare_ligand(sdf_path: Path, output: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.stat().st_size > 100:
        return output
    result = subprocess.run([OBABEL_BIN, str(sdf_path), "-O", str(output)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
    return output if result.returncode == 0 and output.exists() and output.stat().st_size > 100 else None


def dock_one(task):
    arm, pocket, sample_index, sdf_path, receptor = task
    out_dir = EXP / "vina" / arm / pocket
    ligand = out_dir / f"sample_{sample_index}.pdbqt"
    docked = out_dir / f"sample_{sample_index}_docked.pdbqt"
    mol = load_mol(Path(sdf_path), sanitize=False)
    if mol is None or mol.GetNumConformers() == 0:
        return {"arm": arm, "pocket": pocket, "sample_index": sample_index, "vina": np.nan, "status": "invalid_sdf"}
    if prepare_ligand(Path(sdf_path), ligand) is None:
        return {"arm": arm, "pocket": pocket, "sample_index": sample_index, "vina": np.nan, "status": "ligand_fail"}
    center = np.asarray(mol.GetConformer().GetPositions()).mean(axis=0)
    cmd = [
        VINA_BIN, "--receptor", str(receptor), "--ligand", str(ligand),
        "--center_x", f"{center[0]:.4f}", "--center_y", f"{center[1]:.4f}", "--center_z", f"{center[2]:.4f}",
        "--size_x", "22", "--size_y", "22", "--size_z", "22",
        "--exhaustiveness", "8", "--out", str(docked), "--cpu", "1",
    ]
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90)
    except subprocess.TimeoutExpired:
        return {"arm": arm, "pocket": pocket, "sample_index": sample_index, "vina": np.nan, "status": "timeout"}
    if result.returncode != 0:
        return {"arm": arm, "pocket": pocket, "sample_index": sample_index, "vina": np.nan, "status": "vina_fail"}
    for line in result.stdout.splitlines():
        parts = line.split()
        if parts and parts[0] == "1" and len(parts) >= 2:
            try:
                return {"arm": arm, "pocket": pocket, "sample_index": sample_index, "vina": float(parts[1]), "status": "ok"}
            except ValueError:
                pass
    return {"arm": arm, "pocket": pocket, "sample_index": sample_index, "vina": np.nan, "status": "parse_fail"}


def run_docking(raw: pd.DataFrame, processes: int):
    manifest = read_manifest()
    receptors = {p["alias"]: ROOT / p["receptor_pdbqt"] for p in manifest["pockets"]}
    tasks = [
        (row.arm, row.pocket, int(row.sample_index), row.path, receptors[row.pocket])
        for row in raw[raw.valid == 1].itertuples()
    ]
    rows = []
    start = time.time()
    with Pool(processes=processes) as pool:
        for idx, result in enumerate(pool.imap_unordered(dock_one, tasks), 1):
            rows.append(result)
            if idx % 20 == 0 or idx == len(tasks):
                print(f"DOCK {idx}/{len(tasks)} ok={sum(x['status'] == 'ok' for x in rows)} elapsed={time.time()-start:.1f}s", flush=True)
    return pd.DataFrame(rows)


def aggregate(raw: pd.DataFrame):
    metrics = [
        "QED", "SA_norm", "Lipinski", "LogP", "MW", "bond_mse", "ligand_clash_rate",
        "pl_pair_clash_rate_1p8", "min_pl_dist", "contact_ratio", "center_dist_norm", "mmff94s_energy",
        *[f"atom_penetration_lt_{str(t).replace('.', 'p')}" for t in THRESHOLDS],
    ]
    if "vina" in raw:
        metrics.append("vina")
    valid = raw[raw.valid == 1].copy()
    summary = valid.groupby("arm")[metrics].mean().reset_index()
    counts = valid.groupby("arm").size().rename("retained").reset_index()
    summary = summary.merge(counts, on="arm")
    summary["retained_fraction_of_60"] = summary["retained"] / 60.0
    summary["diversity"] = summary.arm.map({arm: diversity(valid[valid.arm == arm]) for arm in ARMS})
    return summary, metrics


def paired_bootstrap(raw: pd.DataFrame, metrics):
    pocket_means = raw[raw.valid == 1].groupby(["arm", "pocket"])[metrics].mean().reset_index()
    results = []
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for arm, control_name in CONTRASTS:
        control = pocket_means[pocket_means.arm == control_name].set_index("pocket")
        treatment = pocket_means[pocket_means.arm == arm].set_index("pocket")
        common = sorted(set(control.index) & set(treatment.index))
        for metric in metrics:
            diff = treatment.loc[common, metric].to_numpy(float) - control.loc[common, metric].to_numpy(float)
            diff = diff[np.isfinite(diff)]
            if not len(diff):
                continue
            indices = rng.integers(0, len(diff), size=(BOOTSTRAP_N, len(diff)))
            boot = diff[indices].mean(axis=1)
            results.append({
                "contrast": f"{arm}-{control_name}", "arm": arm, "control": control_name,
                "metric": metric, "pockets": int(len(diff)), "mean_diff": float(diff.mean()),
                "ci_low": float(np.quantile(boot, 0.025)), "ci_high": float(np.quantile(boot, 0.975)),
                "pocket_win_rate_lower": float((diff < 0).mean()),
                "pocket_win_rate_higher": float((diff > 0).mean()),
            })
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-docking", action="store_true")
    parser.add_argument("--processes", type=int, default=10)
    args = parser.parse_args()
    metrics_dir = EXP / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    raw = collect_raw()
    if args.run_docking:
        docking = run_docking(raw, args.processes)
        docking.to_csv(metrics_dir / "docking_results.csv", index=False)
    elif (metrics_dir / "docking_results.csv").exists():
        docking = pd.read_csv(metrics_dir / "docking_results.csv")
    else:
        docking = pd.DataFrame()
    if not docking.empty:
        raw = raw.merge(docking[["arm", "pocket", "sample_index", "vina", "status"]], on=["arm", "pocket", "sample_index"], how="left")
    raw.to_csv(metrics_dir / "per_molecule_metrics.csv", index=False)
    summary, metrics = aggregate(raw)
    summary.to_csv(metrics_dir / "arm_summary.csv", index=False)
    bootstrap = paired_bootstrap(raw, metrics)
    bootstrap.to_csv(metrics_dir / "paired_pocket_bootstrap.csv", index=False)
    print("\nARM SUMMARY")
    print(summary.to_string(index=False))
    focus = bootstrap[bootstrap.metric.isin(["vina", "QED", "SA_norm", "bond_mse", "pl_pair_clash_rate_1p8", "min_pl_dist", "atom_penetration_lt_1p8", "mmff94s_energy"])]
    print("\nPAIRED POCKET CONTRASTS VS FULL_RAW")
    print(focus.to_string(index=False))
    print(f"\nWROTE {metrics_dir}")


if __name__ == "__main__":
    main()
