import argparse
import csv
import hashlib
import json
import os
import pathlib
import random
import sys
import time
import traceback

BASE = pathlib.Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(BASE / "source"))
os.chdir(BASE / "source")

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, QED
RDLogger.DisableLog("rdApp.*")

import sample_for_pdb as api
from evaluation import sascorer
from same_state_sampler import SameStateSampler, capture_rng, restore_rng

STAGES = (10, 30, 50, 70, 90)
BRANCHES = ("shadow", "raw4", "matched4")
FOLLOW_BATCH = api.FOLLOW_BATCH


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def clone_kwargs(d):
    return {k: v.clone() if torch.is_tensor(v) else v for k, v in d.items()}


def save_json(path, value):
    path = pathlib.Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def sha_tensor(t):
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()


def make_batch(pdb, s, info, config):
    seed_all(s)
    transform = api.Compose([
        api.LigandCountNeighbors(),
        api.FeaturizeProteinAtom(config.dataset.name, pocket=True),
        api.FeaturizeLigandAtom(config.dataset.name, pocket=True),
        api.CountNodesPerGraph(),
        api.GetAdj(only_prot=True),
    ])
    data = transform(api.pdb_to_pocket_data(str(pdb), None))
    dl, _ = api.construct_dataset_pocket(
        1, 1, info, 20, 20, None, None,
        data.protein_atom_feature.float(),
        data.protein_atom_feature_full.float(),
        data.protein_pos,
        data.protein_bond_index,
    )
    batch = api.Batch.from_data_list(dl[0], follow_batch=FOLLOW_BATCH).to("cuda")
    return dict(
        ligand_atom_type=batch.ligand_atom_feature.float(),
        ligand_pos_init=batch.ligand_pos,
        ligand_bond_index=batch.ligand_bond_index,
        ligand_bond_type=batch.ligand_bond_type,
        ligand_num_node=batch.ligand_num_node,
        ligand_batch=batch.ligand_atom_feature_batch,
        protein_atom_type=batch.protein_atom_feature,
        protein_atom_feature_full=batch.protein_atom_feature_full,
        protein_pos=batch.protein_pos,
        protein_bond_index=batch.protein_bond_index,
        protein_backbone_mask=None,
        protein_batch=batch.protein_atom_feature_full_batch,
        num_graphs=1,
        extend_order=False,
        n_steps=100,
        step_lr=1e-6,
        w_global_pos=1.0,
        w_global_node=1.0,
        w_local_pos=1.0,
        w_local_node=1.0,
        global_start_sigma=float("inf"),
        sampling_type="generalized",
        eta=1.0,
        grad_mode="projected",
        clash_cutoff=1.8,
        atom_prior_scale=1.0,
        context=None,
    )


def absolute_final(state, kw, mdm):
    protein_final = mdm.scatter_mean(state["protein_pos"], kw["protein_batch"], dim=0)
    shift = state["original_protein_com"] - protein_final
    pos = state["ligand_pos"] + shift[kw["ligand_batch"]]
    protein = state["protein_pos"] + shift[kw["protein_batch"]]
    return pos, protein, state["ligand_atom_type"]


def final_metrics(state, kw, mdm, dest):
    pos, protein, atoms = absolute_final(state, kw, mdm)
    row = {
        "finite": bool(torch.isfinite(pos).all() and torch.isfinite(atoms).all()),
        "reconstruction_ok": False,
        "connected": False,
        "qed": None,
        "sa_raw": None,
        "mol_weight": None,
        "mmff94_raw_energy": None,
    }
    if not row["finite"]:
        return row
    dist = torch.cdist(pos, protein)
    row.update(
        raw_pl_clash_atom_fraction=float((dist.min(1).values < 1.8).float().mean()),
        raw_pl_min_distance=float(dist.min()),
        raw_pl_clash_energy=float(torch.relu(1.8 - dist).square().mean()),
        final_coordinate_sha256=sha_tensor(pos),
        final_feature_sha256=sha_tensor(atoms),
    )
    p = pos.detach().cpu()
    a = atoms.detach().cpu()
    try:
        elements = torch.tensor([int(api.atomic_numbers_crossdock[m]) for m in torch.argmax(a[:, :8], dim=1)])
        inds = torch.argmax(a[:, 8:], dim=1)
        ind = torch.zeros((len(p), len(api.ATOM_FAMILIES)), dtype=torch.int64)
        for n, k in enumerate(inds):
            ind[n, k] = 1
        mol = api.reconstruct_from_generated(p, elements, ind)
        sm = api.mol2smiles(mol)
        if sm is None:
            raise ValueError("No SMILES after reconstruction")
        row.update(
            reconstruction_ok=True,
            connected="." not in sm,
            smiles=sm,
            heavy_atoms=int(mol.GetNumHeavyAtoms()),
        )
        writer = Chem.SDWriter(str(dest / "molecule.sdf"))
        writer.write(mol)
        writer.close()
        if row["connected"]:
            for name, fn in (
                ("qed", QED.qed),
                ("sa_raw", sascorer.calculateScore),
                ("mol_weight", Descriptors.MolWt),
            ):
                try:
                    row[name] = float(fn(mol))
                except Exception as e:
                    row[name + "_error"] = str(e)
            try:
                props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
                if props is not None:
                    ff = AllChem.MMFFGetMoleculeForceField(mol, props)
                    if ff is not None:
                        row["mmff94_raw_energy"] = float(ff.CalcEnergy())
            except Exception as e:
                row["mmff_error"] = str(e)
    except Exception as e:
        row["reconstruction_error"] = type(e).__name__ + ": " + str(e)
    return row


def observer_equivalence(model, mdm, kw):
    rng = capture_rng()
    params = clone_kwargs(kw)
    params.update(guidance_scale=0.0, guidance_start=0, guidance_end=999)

    original_net = model.net
    net_outputs = []

    def capture_net(*args, **kwargs):
        out = original_net(*args, **kwargs)
        net_outputs.append(out)
        return out

    object.__setattr__(model, "net", capture_net)
    restore_rng(rng)
    with torch.no_grad():
        ref = model.langevin_dynamics_sample(**params)
    cpu_after = torch.get_rng_state()
    cuda_after = torch.cuda.get_rng_state_all()

    replay = iter(net_outputs)
    object.__setattr__(model, "net", lambda *args, **kwargs: next(replay))
    restore_rng(rng)
    harness = SameStateSampler(model, mdm, kw)
    with torch.no_grad():
        test_state, snapshots, states, trace = harness.run_base()
    object.__setattr__(model, "net", original_net)

    pos_errors = [float((ref[1][k - 1].cuda() - states[k]["ligand_pos"]).abs().max()) for k in range(1, 101)]
    atom_error = float((ref[2] - test_state["ligand_atom_type"]).abs().max())
    same_rng = torch.equal(cpu_after, torch.get_rng_state()) and all(
        torch.equal(a, b) for a, b in zip(cuda_after, torch.cuda.get_rng_state_all())
    )
    return {
        "test": "fixed network-output replay against unmodified sampler",
        "frames": len(trace) - 1,
        "max_coordinate_difference": max(pos_errors),
        "max_atom_feature_difference": atom_error,
        "rng_unchanged": bool(same_rng),
        "float32_tolerance": 1e-5,
        "pass": max(pos_errors) < 1e-5 and atom_error < 1e-5 and same_rng,
    }


def save_trace(path, rows):
    keys = []
    for row in rows:
        for k in row:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def run(args):
    out = BASE / ("smoke" if args.smoke else "results")
    out.mkdir(exist_ok=True)
    ckpt = torch.load(BASE / "500.pt", map_location="cpu")
    config = ckpt["config"]
    info = api.get_dataset_info("crossdock_pocket", False)
    model = api.get_model(config.model).cuda()
    model.load_state_dict(ckpt["model"])
    model.eval()
    mdm = sys.modules[type(model).__module__]
    mdm.tqdm = lambda it, **kwargs: it

    pockets = json.loads((BASE / "pockets.json").read_text())
    if args.smoke:
        pockets = pockets[:1]
    elif args.max_pockets:
        pockets = pockets[:args.max_pockets]
    seeds = [2021] if args.smoke else [2021, 2022, 2023]
    attempts = 1 if args.smoke else args.attempts

    protocol = {
        "stage": "same_state_causal_development",
        "created": time.time(),
        "pockets": pockets,
        "seeds": seeds,
        "attempts_per_seed": attempts,
        "n_steps": 100,
        "atoms": 20,
        "stages_generation_progress": list(STAGES),
        "intervention_steps": 4,
        "branches": list(BRANCHES),
        "raw_scale": 0.01,
        "matched_step_l2_norm": 0.01 * (20 ** 0.5),
        "base_and_shadow_relation": "base uninterrupted suffix versus restored no-intervention shadow with identical saved RNG",
        "primary_estimand": "within-state branch minus shadow, clustered by pocket",
        "status": "development, not held-out confirmatory evidence",
        "docking": False,
    }
    save_json(out / "protocol.json", protocol)

    if args.smoke:
        kw = make_batch(pockets[0], 202100000, info, config)
        check = observer_equivalence(model, mdm, kw)
        save_json(out / "observer_equivalence.json", check)
        if not check["pass"]:
            raise AssertionError(check)

    completed = 0
    total = len(pockets) * len(seeds) * attempts
    for pi, pdb in enumerate(pockets):
        for seed_group in seeds:
            for attempt in range(attempts):
                actual_seed = seed_group * 100000 + pi * 100 + attempt
                block = out / f"p{pi:02d}_s{seed_group}_a{attempt:02d}"
                block.mkdir(exist_ok=True)
                if (block / "COMPLETE.json").exists():
                    completed += 1
                    continue
                started = time.time()
                result_rows = []
                try:
                    kw = make_batch(pdb, actual_seed, info, config)
                    initial_rng = capture_rng()
                    sampler = SameStateSampler(model, mdm, kw, stages=STAGES)
                    restore_rng(initial_rng)
                    with torch.no_grad():
                        base_final, snapshots, base_states, base_trace = sampler.run_base()
                    save_trace(block / "base_trace.csv", base_trace)
                    base_dir = block / "base"
                    base_dir.mkdir(exist_ok=True)
                    base_row = {
                        "pocket_index": pi,
                        "pocket": pdb,
                        "seed_group": seed_group,
                        "attempt": attempt,
                        "actual_seed": actual_seed,
                        "stage": 0,
                        "branch": "base_uninterrupted",
                        "initial_coordinate_sha256": sha_tensor(kw["ligand_pos_init"]),
                        "initial_feature_sha256": sha_tensor(kw["ligand_atom_type"]),
                        **final_metrics(base_final, kw, mdm, base_dir),
                    }
                    save_json(base_dir / "result.json", base_row)
                    result_rows.append(base_row)

                    branch_order = [(stage, branch) for stage in STAGES for branch in BRANCHES]
                    random.Random(actual_seed + 17).shuffle(branch_order)
                    for stage, branch in branch_order:
                        dest = block / f"k{stage:03d}_{branch}"
                        dest.mkdir(exist_ok=True)
                        with torch.no_grad():
                            final_state, trace = sampler.run_branch(snapshots[stage], branch)
                        save_trace(dest / "trace.csv", trace)
                        row = {
                            "pocket_index": pi,
                            "pocket": pdb,
                            "seed_group": seed_group,
                            "attempt": attempt,
                            "actual_seed": actual_seed,
                            "stage": stage,
                            "branch": branch,
                            **final_metrics(final_state, kw, mdm, dest),
                        }
                        base_ref = base_states[100]
                        row["centered_final_coord_max_vs_base"] = float(
                            (final_state["ligand_pos"] - base_ref["ligand_pos"]).abs().max()
                        )
                        row["centered_final_atom_max_vs_base"] = float(
                            (final_state["ligand_atom_type"] - base_ref["ligand_atom_type"]).abs().max()
                        )
                        guided_rows = [x for x in trace if x.get("guided")]
                        row["actual_guided_updates"] = len(guided_rows)
                        row["actual_cumulative_correction_norm"] = sum(
                            x.get("actual_correction_norm", 0.0) for x in guided_rows
                        )
                        row["actual_immediate_energy_drop_sum"] = sum(
                            x.get("immediate_energy_drop", 0.0) for x in guided_rows
                        )
                        save_json(dest / "result.json", row)
                        result_rows.append(row)

                    save_trace(block / "results.csv", result_rows)
                    save_json(block / "COMPLETE.json", {
                        "seconds": time.time() - started,
                        "rows": len(result_rows),
                        "time": time.time(),
                    })
                except Exception as e:
                    (block / "traceback.txt").write_text(traceback.format_exc())
                    save_json(block / "FAILED.json", {
                        "error": type(e).__name__ + ": " + str(e),
                        "seconds": time.time() - started,
                        "time": time.time(),
                    })
                    raise
                completed += 1
                save_json(out / "progress.json", {
                    "completed_blocks": completed,
                    "total_blocks": total,
                    "last": {"pocket_index": pi, "seed_group": seed_group, "attempt": attempt},
                    "time": time.time(),
                })
                print("FINISHED", completed, total, pi, seed_group, attempt, time.time() - started, flush=True)
    save_json(out / "COMPLETE.json", {"completed_blocks": completed, "time": time.time()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--max-pockets", type=int, default=0)
    p.add_argument("--attempts", type=int, default=4)
    run(p.parse_args())
