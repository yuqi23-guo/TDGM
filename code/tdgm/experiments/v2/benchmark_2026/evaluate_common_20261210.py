from __future__ import annotations

import csv
import math
import os
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import QED


# Keep the evaluator runnable from its benchmark subdirectory while importing
# the frozen TDGM reconstruction code from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def ideal_bond_length(bond: Chem.Bond) -> float:
    pair = tuple(sorted((bond.GetBeginAtom().GetSymbol(), bond.GetEndAtom().GetSymbol())))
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


def load_protein(path: str | Path) -> np.ndarray:
    coords = []
    with Path(path).open() as handle:
        for line in handle:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            if line[76:78].strip() == "H":
                continue
            coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    if not coords:
        raise RuntimeError(f"no protein heavy atoms parsed from {path}")
    return np.asarray(coords, dtype=float)


def geometry_metrics(xyz: np.ndarray, protein: np.ndarray) -> dict[str, float]:
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) == 0:
        raise ValueError(f"invalid coordinates: {xyz.shape}")
    distances = np.linalg.norm(xyz[:, None, :] - protein[None, :, :], axis=-1)
    nearest = distances.min(axis=1)
    return {
        "minpl": float(nearest.min()),
        "meanmin": float(nearest.mean()),
        "clash25": float((nearest < 2.5).mean()),
    }


def molecule_metrics(molecule: Chem.Mol) -> dict[str, float]:
    Chem.SanitizeMol(molecule)
    heavy = Chem.RemoveHs(molecule)
    Chem.SanitizeMol(heavy)
    conformer = heavy.GetConformer()
    xyz = np.asarray(conformer.GetPositions(), dtype=float)
    observed = [
        np.linalg.norm(xyz[bond.GetBeginAtomIdx()] - xyz[bond.GetEndAtomIdx()])
        for bond in heavy.GetBonds()
    ]
    target = [ideal_bond_length(bond) for bond in heavy.GetBonds()]
    bond_error = float(np.mean(np.abs(np.asarray(observed) - np.asarray(target)))) if observed else math.nan
    return {"qed": float(QED.qed(heavy)), "bond": bond_error, "xyz": xyz}


def failure(reason: str) -> dict[str, float | int | str]:
    return {
        "valid": 0,
        "qed": math.nan,
        "bond": math.nan,
        "minpl": math.nan,
        "meanmin": math.nan,
        "clash25": math.nan,
        "steric": 0,
        "joint": 0,
        "failure_reason": reason,
    }


def finalize(valid: int, qed: float, bond: float, geom: dict[str, float], reason: str = "") -> dict:
    steric = int(valid and geom["minpl"] >= 2.0)
    joint = int(steric and math.isfinite(bond) and bond <= 0.10)
    return {
        "valid": int(valid),
        "qed": qed,
        "bond": bond,
        **geom,
        "steric": steric,
        "joint": joint,
        "failure_reason": reason,
    }


def evaluate_sdf(path: str | Path, protein: np.ndarray) -> dict:
    path = Path(path)
    if not path.is_file():
        return failure("missing_sdf")
    molecule = Chem.MolFromMolFile(str(path), sanitize=False, removeHs=False, strictParsing=True)
    if molecule is None:
        return failure("sdf_parse_failed")
    try:
        metrics = molecule_metrics(molecule)
        geom = geometry_metrics(metrics.pop("xyz"), protein)
        return finalize(1, metrics["qed"], metrics["bond"], geom)
    except Exception as exc:
        return failure(f"sdf_sanitize_failed:{type(exc).__name__}")


def evaluate_native_sdf_with_raw_npz(
    sdf_path: str | Path, raw_path: str | Path, protein: np.ndarray
) -> dict:
    """Use the released decoder for chemistry and raw coordinates for geometry.

    A failed native decode remains an invalid attempt, but minPL/clash are still
    measurable from the generated coordinates and are therefore not discarded.
    """
    raw_path = Path(raw_path)
    if not raw_path.is_file():
        return failure("missing_raw_npz")
    data = np.load(raw_path)
    geom = geometry_metrics(np.asarray(data["pos"], dtype=float), protein)
    sdf_path = Path(sdf_path) if str(sdf_path) else Path("__missing_native_sdf__")
    if not sdf_path.is_file():
        return finalize(0, math.nan, math.nan, geom, "native_decode_failed")
    molecule = Chem.MolFromMolFile(
        str(sdf_path), sanitize=False, removeHs=False, strictParsing=True
    )
    if molecule is None:
        return finalize(0, math.nan, math.nan, geom, "native_sdf_parse_failed")
    try:
        metrics = molecule_metrics(molecule)
        return finalize(1, metrics["qed"], metrics["bond"], geom)
    except Exception as exc:
        return finalize(
            0,
            math.nan,
            math.nan,
            geom,
            f"native_sdf_sanitize_failed:{type(exc).__name__}",
        )


def evaluate_npz(
    path: str | Path,
    protein: np.ndarray,
    reconstruct: Callable | None = None,
) -> dict:
    path = Path(path)
    if not path.is_file():
        return failure("missing_npz")
    data = np.load(path)
    xyz = np.asarray(data["pos"], dtype=float)
    geom = geometry_metrics(xyz, protein)
    if reconstruct is None:
        from utils.reconstruct import reconstruct_from_generated

        reconstruct = reconstruct_from_generated
    indicators = data["indicators"] if "indicators" in data.files else np.zeros((len(xyz), 8), dtype=np.int64)
    os.environ["TDGM_KEEP_CHARGES"] = "1"
    os.environ["TDGM_VALENCE_PERCEPTION"] = "0"
    try:
        molecule = reconstruct(
            torch.tensor(data["pos"], dtype=torch.float32),
            torch.tensor(data["atomic_numbers"], dtype=torch.long),
            torch.tensor(indicators, dtype=torch.long),
        )
        metrics = molecule_metrics(molecule)
        return finalize(1, metrics["qed"], metrics["bond"], geom)
    except Exception as exc:
        return finalize(0, math.nan, math.nan, geom, f"reconstruct_failed:{type(exc).__name__}")


def evaluate_ledger(ledger_path: str | Path, manifest_path: str | Path, output_path: str | Path) -> None:
    manifest = {row["alias"]: row for row in csv.DictReader(Path(manifest_path).open(), delimiter="\t")}
    rows = list(csv.DictReader(Path(ledger_path).open()))
    output = []
    for row in rows:
        base = {key: row[key] for key in ("method", "alias", "seed", "attempt", "status")}
        if row["alias"] not in manifest:
            raise ValueError(f"unknown alias: {row['alias']}")
        if row["status"] != "ok":
            metrics = failure(row["status"])
        else:
            protein = load_protein(manifest[row["alias"]]["pocket_pdb"])
            source_type = row.get("source_type", "npz")
            path = row.get("path", row.get("npz_path", ""))
            if source_type == "sdf":
                metrics = evaluate_sdf(path, protein)
            elif source_type == "native_sdf_with_raw_npz":
                metrics = evaluate_native_sdf_with_raw_npz(
                    path, row.get("raw_path", ""), protein
                )
            else:
                metrics = evaluate_npz(path, protein)
        output.append({**base, **metrics, "path": row.get("path", row.get("npz_path", ""))})
    fields = list(output[0])
    with Path(output_path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)

