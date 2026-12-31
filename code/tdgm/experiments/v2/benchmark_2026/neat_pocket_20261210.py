from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import traceback
import types
from pathlib import Path

import numpy as np
import torch
import torch_geometric
import yaml
from lightning import seed_everything
from rdkit import Chem


NEAT_ROOT = Path("/root/autodl-tmp/baselines_2026/NEAT-POCKET")
DEFAULT_MANIFEST = Path(
    "/root/autodl-tmp/TDGM_v2_work/experiments/v2/benchmark_2026/manifest_20261210.tsv"
)
DEFAULT_OUTPUT = NEAT_ROOT / "benchmark_20261210"
sys.path.insert(0, str(NEAT_ROOT))

# NEAT's package initializer imports its optional PoseCheck evaluation helper,
# even though generation_from_pdb never calls it.  The released PoseCheck pin
# has no Python 3.12 build, so provide an explicit fail-closed stub instead of
# installing or silently changing the baseline's evaluation stack.
posecheck_module = types.ModuleType("posecheck")


class _UnusedPoseCheck:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("PoseCheck is unavailable in the generation-only environment")


posecheck_module.PoseCheck = _UnusedPoseCheck
posecheck_utils = types.ModuleType("posecheck.utils")
posecheck_chem = types.ModuleType("posecheck.utils.chem")
posecheck_chem.remove_radicals = lambda molecule: molecule
sys.modules.setdefault("posecheck", posecheck_module)
sys.modules.setdefault("posecheck.utils", posecheck_utils)
sys.modules.setdefault("posecheck.utils.chem", posecheck_chem)

from scripts import generation_from_pdb as generation  # noqa: E402

# generation_from_pdb records os.getcwd() at import time; the adapter itself
# lives in the benchmark directory, so point its released relative checkpoint
# resolution back to the cloned NEAT-POCKET repository.
generation.ROOT = str(NEAT_ROOT)


# The frozen benchmark PDBs preserve source atom serials, which are not always
# strictly increasing.  Biotite rejects those serials only when parsing PDB
# CONECT records.  NEAT's released loader already infers standard-residue bonds
# whenever no bond list is present, so skip CONECT parsing while retaining the
# released residue-template inference, atom coordinates and pocket-cutting code.
_original_load_protein_structure = generation.load_protein_structure


def _load_protein_without_pdb_conect(protein_path, add_bonds=True, add_hs=True):
    structure = _original_load_protein_structure(
        protein_path,
        add_bonds=False,
        add_hs=False,
    )
    if add_hs:
        import hydride

        structure, _mask = hydride.add_hydrogen(structure)
        structure.coord = hydride.relax_hydrogen(structure)
    return structure


generation.load_protein_structure = _load_protein_without_pdb_conect

# Hydride may append protein hydrogens after the heavy-atom records.  The
# released SPINDR preprocessor assigns correct residue IDs but its batching
# helper detects a new pocket whenever those IDs decrease.  Stable sorting by
# residue ID restores one contiguous block per residue and leaves the pocket
# point cloud, coordinates and residue membership unchanged.
_original_preprocess_pocket = generation.preprocess_pocket


def _preprocess_pocket_with_contiguous_residues(pocket_path, ligand_path):
    data = _original_preprocess_pocket(pocket_path, ligand_path)
    order = torch.argsort(data.pocket_residue_id, stable=True)
    for attribute in (
        "pocket_x",
        "pocket_pos",
        "pocket_residue_id",
        "pocket_residue_type",
    ):
        setattr(data, attribute, getattr(data, attribute)[order])
    return data


generation.preprocess_pocket = _preprocess_pocket_with_contiguous_residues


def ledger_row(
    alias: str,
    seed: int,
    attempt: int,
    status: str,
    path: str = "",
    raw_path: str = "",
    decode_status: str = "not_generated",
) -> dict:
    return {
        "method": "NEAT-POCKET-2026",
        "alias": alias,
        "seed": seed,
        "attempt": attempt,
        "status": status,
        "source_type": "native_sdf_with_raw_npz",
        "path": path,
        "raw_path": raw_path,
        "decode_status": decode_status,
    }


def write_captured_molecules(
    captured: list[tuple[np.ndarray, Chem.Mol | None]],
    output_dir: Path,
    alias: str,
    seed: int,
    attempts: int,
) -> list[dict]:
    rows = []
    for attempt in range(attempts):
        if attempt >= len(captured):
            rows.append(ledger_row(alias, seed, attempt, "missing_raw_output"))
            continue
        position, molecule = captured[attempt]
        raw_path = output_dir / f"neat_pocket__{alias}__{seed}__{attempt}.npz"
        np.savez_compressed(raw_path, pos=np.asarray(position, dtype=np.float32))
        if molecule is None:
            rows.append(
                ledger_row(
                    alias,
                    seed,
                    attempt,
                    "ok",
                    raw_path=str(raw_path),
                    decode_status="native_decode_failed",
                )
            )
            continue
        sdf_path = output_dir / f"neat_pocket__{alias}__{seed}__{attempt}.sdf"
        writer = Chem.SDWriter(str(sdf_path))
        writer.write(molecule)
        writer.close()
        rows.append(
            ledger_row(
                alias,
                seed,
                attempt,
                "ok",
                path=str(sdf_path),
                raw_path=str(raw_path),
                decode_status="ok",
            )
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seeds", nargs="+", type=int, default=[2021, 2022, 2023])
    parser.add_argument("--attempts", type=int, default=6)
    parser.add_argument("--max-groups", type=int, default=None)
    parser.add_argument("--add-hs", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    os.chdir(NEAT_ROOT)
    args.output.mkdir(parents=True, exist_ok=True)
    config_dir = args.output / "configs"
    sample_dir = args.output / "samples"
    run_root = args.output / "runs"
    config_dir.mkdir(exist_ok=True)
    sample_dir.mkdir(exist_ok=True)
    run_root.mkdir(exist_ok=True)
    manifest = list(csv.DictReader(args.manifest.open(), delimiter="\t"))
    if args.max_groups is not None:
        manifest = manifest[: args.max_groups]
    ledger = []

    for row in manifest:
        alias = row["alias"]
        for seed in args.seeds:
            job_output = run_root / f"{alias}__{seed}"
            config = {
                "protein_path": row["pocket_pdb"],
                "ligand_path": row["ligand_sdf"],
                "fragment_path": None,
                "output_path": str(job_output),
                "checkpoints_path": "trained_models/neat_spindr",
                "data_set": "SPINDR",
                "num_molecules": args.attempts,
                "batch_size": args.attempts,
                "max_atoms": 100,
                "num_time_steps": 60,
                "time_step_spacing": "linear",
                "integration_method": "euler_maruyama",
                "cfg_factor": 0.5,
                "bond_predictor_dir": "trained_models/bond_predictor/bp_spindr",
                "pocket_cutoff": 6.0,
                "add_hs": args.add_hs,
            }
            config_path = config_dir / f"{alias}__{seed}.yaml"
            config_path.write_text(yaml.safe_dump(config, sort_keys=False))
            try:
                torch_geometric.seed_everything(seed)
                seed_everything(seed, workers=True)
                captured: list[tuple[np.ndarray, Chem.Mol | None]] = []
                original_builder = (
                    generation.MoleculeBuilder.generate_rdkit_molecules_via_bond_predictor
                )

                def capture_builder(builder, atom_type, position, batch, *extra, **kwargs):
                    molecules = original_builder(
                        builder, atom_type, position, batch, *extra, **kwargs
                    )
                    batch_cpu = batch.detach().cpu()
                    position_cpu = position.detach().cpu()
                    for index, batch_id in enumerate(torch.unique(batch_cpu, sorted=True)):
                        mask = batch_cpu == batch_id
                        molecule = molecules[index] if index < len(molecules) else None
                        captured.append((position_cpu[mask].numpy(), molecule))
                    return molecules

                generation.MoleculeBuilder.generate_rdkit_molecules_via_bond_predictor = (
                    capture_builder
                )
                old_argv = sys.argv
                sys.argv = ["generation_from_pdb.py", "--config", str(config_path)]
                try:
                    generation.main()
                finally:
                    sys.argv = old_argv
                    generation.MoleculeBuilder.generate_rdkit_molecules_via_bond_predictor = (
                        original_builder
                    )
                ledger.extend(
                    write_captured_molecules(captured, sample_dir, alias, seed, args.attempts)
                )
            except Exception as exc:
                traceback.print_exc()
                ledger.extend(
                    ledger_row(
                        alias,
                        seed,
                        attempt,
                        f"generation_error:{type(exc).__name__}",
                    )
                    for attempt in range(args.attempts)
                )

    ledger_path = args.output / "ledger.csv"
    with ledger_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ledger[0]))
        writer.writeheader()
        writer.writerows(ledger)
    metadata = {
        "method": "NEAT-POCKET-2026",
        "official_commit": "7414f83c6ead18b57120394972dc00ddef7bb0c8",
        "seeds": args.seeds,
        "attempts": args.attempts,
        "groups": len(manifest),
        "ledger_rows": len(ledger),
        "native_decoded": sum(row["decode_status"] == "ok" for row in ledger),
    }
    (args.output / "provenance.json").write_text(json.dumps(metadata, indent=2))
    expected = len(manifest) * len(args.seeds) * args.attempts
    if len(ledger) != expected:
        raise RuntimeError(f"ledger incomplete: {len(ledger)} != {expected}")
    print(
        f"NEAT_LEDGER_PASS rows={len(ledger)} groups={len(manifest)} "
        f"native_decoded={metadata['native_decoded']}"
    )


if __name__ == "__main__":
    main()
