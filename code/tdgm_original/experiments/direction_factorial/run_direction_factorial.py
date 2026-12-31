#!/usr/bin/env python3
"""Run a pocket-blocked directional-guidance diagnostic without editing PMDM."""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EXP = Path(os.environ.get("TDGM_DIRECTION_OUTPUT", ROOT / "outputs/direction_factorial")).expanduser().resolve()
SOURCE_MANIFEST = Path(os.environ.get("TDGM_POCKET_MANIFEST", ROOT / "data/pockets_100.tsv")).expanduser().resolve()
CHECKPOINT = Path(os.environ.get("TDGM_CHECKPOINT", ROOT / "checkpoints/500.pt")).expanduser().resolve()
NUM_POCKETS = 20
NUM_SAMPLES = 3
ORDER_SEED = 20260922

BASE_CONFIG = {
    "guidance_scale": 0.01,
    "lambda_bond": 1.5,
    "lambda_ligand_clash": 2.0,
    "lambda_pl_clash": 4.0,
    "lambda_pocket": 0.4,
    "lambda_center": 0.5,
    "late_geom_boost": 3.0,
    "late_attr_scale": 0.1,
    "mix_alpha_early": 0.6,
    "mix_alpha_middle": 0.4,
    "mix_alpha_late": 0.0,
    "guidance_norm_clip": 3.0,
}

ARMS = {
    "atom_prior_only": {"guidance_scale": 0.0, "guidance_projection": "none"},
    "full_raw": {"guidance_scale": 0.01, "guidance_projection": "none"},
    "full_nearest": {"guidance_scale": 0.01, "guidance_projection": "nearest"},
    "full_mixed_stage": {"guidance_scale": 0.01, "guidance_projection": "mixed_stage"},
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_pockets():
    rows = []
    for line in SOURCE_MANIFEST.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) >= 3:
            rows.append((parts[0], ROOT / parts[1], ROOT / parts[2]))
    if len(rows) < NUM_POCKETS:
        raise RuntimeError(f"Only {len(rows)} pockets found")
    # Pre-declared systematic coverage of the full ordered 100-pocket manifest.
    indices = [round(i * (len(rows) - 1) / (NUM_POCKETS - 1)) for i in range(NUM_POCKETS)]
    return [rows[i] for i in indices], indices


def existing_sdfs(out_dir: Path) -> int:
    gen = out_dir / "generate_ref"
    return len(list(gen.glob("*.sdf"))) if gen.exists() else 0


def command_for(arm: str, pocket_pdb: Path):
    arm_cfg = {**BASE_CONFIG, **ARMS[arm]}
    return [
        "conda", "run", "-n", "mol", "python", "sample_for_pdb.py",
        "--pdb_path", str(pocket_pdb), "--ckpt", str(CHECKPOINT),
        "--num_samples", str(NUM_SAMPLES), "--batch_size", "1", "--num_atom", "20",
        "--save_sdf", "True", "--clip", "1.0", "--n_steps", "100",
        "--w_global_pos", "1.0", "--w_local_pos", "1.0",
        "--w_global_node", "1.0", "--w_local_node", "1.0",
        "--sampling_type", "generalized", "--eta", "1.0", "--grad_mode", "projected",
        "--guidance_scale", str(arm_cfg["guidance_scale"]),
        "--guidance_start", "0", "--guidance_end", "999",
        "--atom_prior_scale", "1.0", "--temporal_guidance_type", "uniform",
        "--physics_energy_type", "four_term",
        "--lambda_bond", str(arm_cfg["lambda_bond"]),
        "--lambda_clash", str(arm_cfg["lambda_ligand_clash"]),
        "--lambda_pl_clash", str(arm_cfg["lambda_pl_clash"]),
        "--lambda_pocket", str(arm_cfg["lambda_pocket"]),
        "--lambda_center", str(arm_cfg["lambda_center"]),
        "--late_geom_boost", str(arm_cfg["late_geom_boost"]),
        "--late_attr_scale", str(arm_cfg["late_attr_scale"]),
        "--bond_target", "1.5", "--ligand_clash_cutoff", "1.2", "--pocket_sigma", "1.0",
        "--guidance_norm_clip", str(arm_cfg["guidance_norm_clip"]),
        "--guidance_projection", arm_cfg["guidance_projection"],
        "--mix_alpha", "0.5",
        "--mix_alpha_early", str(arm_cfg["mix_alpha_early"]),
        "--mix_alpha_middle", str(arm_cfg["mix_alpha_middle"]),
        "--mix_alpha_late", str(arm_cfg["mix_alpha_late"]),
        "--tag", f"direction_factorial_{arm}_{pocket_pdb.parent.name}",
    ]


def main():
    if not SOURCE_MANIFEST.is_file():
        raise FileNotFoundError(f"Set TDGM_POCKET_MANIFEST to a 100-pocket TSV: {SOURCE_MANIFEST}")
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Set TDGM_CHECKPOINT to the pretrained checkpoint: {CHECKPOINT}")
    EXP.mkdir(parents=True, exist_ok=True)
    (EXP / "logs").mkdir(exist_ok=True)
    pockets, indices = read_pockets()
    manifest = {
        "created_at": time.strftime("%F %T %z"),
        "question": "Does pocket-axis projection change the full-energy correction relative to raw guidance under a shared sampler and budget?",
        "independent_unit": "pocket",
        "num_pockets": NUM_POCKETS,
        "num_samples_per_pocket_arm": NUM_SAMPLES,
        "selection_rule": "round(i*(N-1)/(20-1)), i=0..19, before outcomes",
        "selected_indices_zero_based": indices,
        "arm_order_seed": ORDER_SEED,
        "arms": ARMS,
        "base_config": BASE_CONFIG,
        "sha256": {
            "checkpoint": sha256(CHECKPOINT),
            "sampler": sha256(ROOT / "models/epsnet/MDM_pocket_coor_shared.py"),
            "cli": sha256(ROOT / "sample_for_pdb.py"),
            "physics": sha256(ROOT / "utils/physics_guidance.py"),
        },
        "pockets": [
            {"alias": a, "pocket_pdb": str(p), "receptor_pdbqt": str(r)}
            for a, p, r in pockets
        ],
    }
    (EXP / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    (EXP / "pockets_20.tsv").write_text("".join(
        f"{a}\t{p}\t{r}\n" for a, p, r in pockets
    ))

    timings_path = EXP / "timings.json"
    timings = json.loads(timings_path.read_text()) if timings_path.exists() else []
    completed = {(row["arm"], row["pocket"]) for row in timings}
    rng = random.Random(ORDER_SEED)
    for pocket_index, (alias, source_pdb, _receptor) in enumerate(pockets):
        order = list(ARMS)
        rng.shuffle(order)
        print(f"POCKET {pocket_index + 1}/{NUM_POCKETS} {alias} order={order}", flush=True)
        for arm in order:
            out_dir = EXP / arm / alias
            out_dir.mkdir(parents=True, exist_ok=True)
            pocket_pdb = out_dir / f"{alias}_pocket10.pdb"
            if not pocket_pdb.exists():
                shutil.copyfile(source_pdb, pocket_pdb)
            if (arm, alias) in completed:
                print(f"SKIP_COMPLETED arm={arm} pocket={alias} sdfs={existing_sdfs(out_dir)}", flush=True)
                continue
            cmd = command_for(arm, pocket_pdb)
            log_path = EXP / "logs" / f"sample_{arm}_{alias}.log"
            start = time.perf_counter()
            with log_path.open("w") as log:
                result = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            elapsed = time.perf_counter() - start
            count = existing_sdfs(out_dir)
            timings.append({"arm": arm, "pocket": alias, "seconds": elapsed, "returncode": result.returncode, "sdfs": count})
            timings_path.write_text(json.dumps(timings, indent=2))
            print(f"DONE arm={arm} pocket={alias} rc={result.returncode} sdfs={count} sec={elapsed:.2f}", flush=True)
            if result.returncode != 0:
                print(f"FAILED: see {log_path}", file=sys.stderr, flush=True)
                sys.exit(result.returncode)
            if count < NUM_SAMPLES:
                print(f"RETENTION_SHORTFALL arm={arm} pocket={alias} retained={count} target={NUM_SAMPLES}", flush=True)
    print("SAMPLING_COMPLETE " + time.strftime("%F %T %z"), flush=True)


if __name__ == "__main__":
    main()
