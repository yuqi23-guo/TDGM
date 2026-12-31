from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem


PFM_ROOT = Path("/root/autodl-tmp/baselines_2026/PFM")
DEFAULT_MANIFEST = Path(
    "/root/autodl-tmp/TDGM_v2_work/experiments/v2/benchmark_2026/manifest_20261210.tsv"
)
DEFAULT_OUTPUT = Path("/root/autodl-tmp/baselines_2026/PFM/benchmark_20261210")

# The released PFM code predates NumPy 1.24 and still refers to removed aliases.
if not hasattr(np, "int"):
    np.int = int  # type: ignore[attr-defined]
if not hasattr(np, "long"):
    np.long = int  # type: ignore[attr-defined]
if not hasattr(np, "bool"):
    np.bool = bool  # type: ignore[attr-defined]

sys.path.insert(0, str(PFM_ROOT))

import utils.misc as misc  # noqa: E402
import utils.transforms as trans  # noqa: E402
from datasets.pl_data import ProteinLigandData, torchify_dict  # noqa: E402
from egnn.DotGat import DotPre_FM  # noqa: E402
from scripts.flow_matching_utils import CFM_CD_PERTURB  # noqa: E402
from scripts.prior_distributions import PositionFeaturePrior_PFM  # noqa: E402
from scripts.sampling import sample_ode_pfm  # noqa: E402
from utils import data as input_data  # noqa: E402
from utils import reconstruct as native_reconstruct  # noqa: E402
from utils.checkpoint import (  # noqa: E402
    configure_model_for_variant,
    detect_model_variant,
    load_checkpoint,
    load_model_state,
    load_predictor_state,
)


def load_models(device: str):
    training_config = misc.load_config(str(PFM_ROOT / "configs/training_pfm.yml"))
    checkpoint = load_checkpoint(str(PFM_ROOT / "model_params/pfm.pth"), device)
    variant = detect_model_variant(checkpoint)
    configure_model_for_variant(training_config.model, variant)

    network = DotPre_FM(training_config.model, 27, 12)
    x_predictor = DotPre_FM(training_config.modelp, 27, 12)
    h_predictor = DotPre_FM(training_config.modelp, 27, 12)
    load_model_state(network, checkpoint, expected_variant="pfm")
    load_predictor_state(
        x_predictor, str(PFM_ROOT / "model_params/x_predictor.pth"), device
    )
    load_predictor_state(
        h_predictor, str(PFM_ROOT / "model_params/h_predictor.pth"), device
    )

    flow = CFM_CD_PERTURB(training_config.train.sigma_pos).to(device)
    flow.load_state_dict(checkpoint["FM_state_dict"], strict=True)
    prior = PositionFeaturePrior_PFM(n_dim=3, in_node_nf=12)
    return (
        training_config,
        network.to(device).eval(),
        x_predictor.to(device).eval(),
        h_predictor.to(device).eval(),
        flow.x_perturb.detach(),
        flow.h_perturb.detach(),
        prior,
    )


def make_input(row: dict, ligand_mode: str) -> ProteinLigandData:
    protein = input_data.PDBProtein(row["pocket_pdb"]).to_dict_atom()
    ligand = input_data.parse_sdf_file(row["ligand_sdf"])
    data = ProteinLigandData.from_protein_ligand_dicts(
        protein_dict=torchify_dict(protein),
        ligand_dict=torchify_dict(ligand),
    )
    data.protein_filename = row["pocket_pdb"]
    data.ligand_filename = row["ligand_sdf"]
    data = trans.FeaturizeProteinAtom()(data)
    data = trans.FeaturizeLigandAtom(ligand_mode)(data)
    data = trans.FeaturizeLigandBond()(data)
    if data.protein_pos.shape[0] == 0:
        raise ValueError("empty protein pocket")
    return data


def failure_rows(alias: str, seed: int, attempts: int, reason: str) -> list[dict]:
    return [
        {
            "method": "PFM-2026",
            "alias": alias,
            "seed": seed,
            "attempt": attempt,
            "status": reason,
            "source_type": "native_sdf_with_raw_npz",
            "path": "",
            "raw_path": "",
            "decode_status": "not_generated",
        }
        for attempt in range(attempts)
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seeds", nargs="+", type=int, default=[2021, 2022, 2023])
    parser.add_argument("--attempts", type=int, default=6)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--max-groups", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    sample_dir = args.output / "samples"
    sample_dir.mkdir(exist_ok=True)
    manifest = list(csv.DictReader(args.manifest.open(), delimiter="\t"))
    if args.max_groups is not None:
        manifest = manifest[: args.max_groups]

    (
        config,
        network,
        x_predictor,
        h_predictor,
        x_para,
        h_para,
        prior,
    ) = load_models(args.device)
    ligand_mode = str(config.data.transform.ligand_atom_mode)
    aromatic_column = input_data.ATOM_FAMILIES_ID["Aromatic"]
    ledger: list[dict] = []

    for row in manifest:
        alias = row["alias"]
        try:
            data = make_input(row, ligand_mode)
        except Exception as exc:
            reason = f"input_error:{type(exc).__name__}"
            for seed in args.seeds:
                ledger.extend(failure_rows(alias, seed, args.attempts, reason))
            traceback.print_exc()
            continue

        for seed in args.seeds:
            misc.seed_all(seed)
            try:
                with torch.no_grad():
                    positions, types = sample_ode_pfm(
                        args.device,
                        data,
                        x_predictor,
                        h_predictor,
                        x_para,
                        h_para,
                        prior,
                        network,
                        num_mole=args.attempts,
                        num_steps=args.steps,
                    )
                if len(positions) != args.attempts or len(types) != args.attempts:
                    raise RuntimeError(
                        f"unexpected batch size positions={len(positions)} types={len(types)}"
                    )
                for attempt, (position, atom_type) in enumerate(zip(positions, types)):
                    if torch.is_tensor(position):
                        position = position.detach().cpu().numpy()
                    position = np.asarray(position, dtype=np.float32)
                    atom_type = torch.as_tensor(atom_type).detach().cpu()
                    atomic_numbers = np.asarray(
                        trans.get_atomic_number_from_index(atom_type, ligand_mode),
                        dtype=np.int64,
                    )
                    aromatic = np.asarray(
                        trans.is_aromatic_from_index(atom_type, ligand_mode),
                        dtype=np.int64,
                    )
                    if position.shape != (len(atomic_numbers), 3):
                        raise RuntimeError(
                            f"shape mismatch pos={position.shape} atoms={atomic_numbers.shape}"
                        )
                    indicators = np.zeros(
                        (len(atomic_numbers), len(input_data.ATOM_FAMILIES_ID)),
                        dtype=np.int64,
                    )
                    indicators[:, aromatic_column] = aromatic
                    path = sample_dir / f"pfm__{alias}__{seed}__{attempt}.npz"
                    np.savez_compressed(
                        path,
                        pos=position,
                        atomic_numbers=atomic_numbers,
                        indicators=indicators,
                    )
                    sdf_path = sample_dir / f"pfm__{alias}__{seed}__{attempt}.sdf"
                    decode_status = "ok"
                    try:
                        molecule = native_reconstruct.reconstruct_from_generated(
                            position,
                            atomic_numbers,
                            aromatic.astype(bool).tolist(),
                        )
                        Chem.SanitizeMol(molecule)
                        writer = Chem.SDWriter(str(sdf_path))
                        writer.write(molecule)
                        writer.close()
                        if not sdf_path.is_file() or sdf_path.stat().st_size == 0:
                            raise RuntimeError("empty native SDF")
                    except Exception as exc:
                        decode_status = f"native_decode_failed:{type(exc).__name__}"
                        sdf_path = Path("")
                    ledger.append(
                        {
                            "method": "PFM-2026",
                            "alias": alias,
                            "seed": seed,
                            "attempt": attempt,
                            "status": "ok",
                            "source_type": "native_sdf_with_raw_npz",
                            "path": str(sdf_path) if str(sdf_path) != "." else "",
                            "raw_path": str(path),
                            "decode_status": decode_status,
                        }
                    )
            except Exception as exc:
                traceback.print_exc()
                ledger.extend(
                    failure_rows(
                        alias,
                        seed,
                        args.attempts,
                        f"generation_error:{type(exc).__name__}",
                    )
                )

    ledger_path = args.output / "ledger.csv"
    with ledger_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ledger[0]))
        writer.writeheader()
        writer.writerows(ledger)
    metadata = {
        "method": "PFM-2026",
        "official_commit": "195ba177b245c2cdf80c5ea65a9c163f1e7c0d36",
        "checkpoint_sha256": "018fbb6feacfe7f61955ab1332e04bc9adbcaa746d9266940ab9ace81996a86e",
        "seeds": args.seeds,
        "attempts": args.attempts,
        "steps": args.steps,
        "groups": len(manifest),
        "ledger_rows": len(ledger),
        "torch": torch.__version__,
    }
    (args.output / "provenance.json").write_text(json.dumps(metadata, indent=2))
    expected = len(manifest) * len(args.seeds) * args.attempts
    if len(ledger) != expected:
        raise RuntimeError(f"ledger incomplete: {len(ledger)} != {expected}")
    print(f"PFM_LEDGER_PASS rows={len(ledger)} groups={len(manifest)}")


if __name__ == "__main__":
    main()
