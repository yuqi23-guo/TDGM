
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/root/autodl-tmp/PMDM')
DATA = ROOT / 'data/crossdock_valid100_pockets_20260704'
TARGET_PER_POCKET = 10
TMP_ROOT = ROOT / 'experiments/fill_to_1000_tmp_20260710'
MAX_ATTEMPTS = 30
RUNS = [
    {
        'model': 'pmdm_guidance0',
        'exp': ROOT / 'experiments/pmdm_valid100_best10_20260705',
        'tag_prefix': 'pmdm_valid100_best10',
        'args': ['--guidance_scale','0.0','--guidance_start','0','--guidance_end','999','--atom_prior_scale','1.0','--temporal_guidance_type','none'],
    },
    {
        'model': 'ms653_struct12',
        'exp': ROOT / 'experiments/mixed_stage_valid100_best10_20260704',
        'tag_prefix': 'valid100_best10',
        'args': ['--guidance_scale','0.01','--guidance_start','0','--guidance_end','999','--atom_prior_scale','1.0','--temporal_guidance_type','uniform','--physics_energy_type','four_term','--lambda_bond','1.2','--lambda_clash','1.2','--lambda_pocket','1.0','--lambda_center','1.0','--bond_target','1.5','--ligand_clash_cutoff','1.2','--pocket_sigma','1.0','--guidance_norm_clip','5.0','--guidance_projection','mixed_stage','--mix_alpha','0.5','--mix_alpha_early','0.6','--mix_alpha_middle','0.5','--mix_alpha_late','0.3'],
    },
    {
        'model': 'plclash_lategeom_v1',
        'exp': ROOT / 'experiments/opt_plclash_lategeom_valid100_best10_20260705',
        'tag_prefix': 'opt_plclash_lategeom',
        'args': ['--guidance_scale','0.01','--guidance_start','0','--guidance_end','999','--atom_prior_scale','1.0','--temporal_guidance_type','uniform','--physics_energy_type','four_term','--lambda_bond','1.5','--lambda_clash','2.0','--lambda_pl_clash','4.0','--lambda_pocket','0.4','--lambda_center','0.5','--late_geom_boost','3.0','--late_attr_scale','0.1','--bond_target','1.5','--ligand_clash_cutoff','1.2','--pocket_sigma','1.0','--guidance_norm_clip','3.0','--guidance_projection','mixed_stage','--mix_alpha','0.5','--mix_alpha_early','0.6','--mix_alpha_middle','0.4','--mix_alpha_late','0.0'],
    },
    {
        'model': 'hybrid_bindgeom_v1',
        'exp': ROOT / 'experiments/hybrid_bindgeom_valid100_best10_20260706',
        'tag_prefix': 'hybrid_bindgeom',
        'args': ['--guidance_scale','0.01','--guidance_start','0','--guidance_end','999','--atom_prior_scale','1.0','--temporal_guidance_type','uniform','--physics_energy_type','four_term','--split_four_term_grad','--split_geom_components','--lambda_bond','1.5','--lambda_clash','2.5','--lambda_pl_clash','4.0','--lambda_pocket','0.4','--lambda_center','0.5','--late_geom_boost','3.0','--late_attr_scale','0.1','--bond_target','1.5','--ligand_clash_cutoff','1.2','--pocket_sigma','1.0','--guidance_norm_clip','2.0','--guidance_projection','mixed_stage','--mix_alpha','0.5','--mix_alpha_early','0.6','--mix_alpha_middle','0.4','--mix_alpha_late','0.0','--ligand_clash_grad_boost','1.5','--geom_component_norm_clip','0.8'],
    },
]
BASE_ARGS = ['conda','run','-n','mol','python','sample_for_pdb.py','--ckpt','checkpoints/500.pt','--batch_size','1','--num_atom','20','--save_sdf','True','--clip','1.0','--n_steps','100','--w_global_pos','1.0','--w_local_pos','1.0','--w_global_node','1.0','--w_local_node','1.0','--sampling_type','generalized','--eta','1.0','--grad_mode','projected']

def selected_pockets():
    lines = (DATA / 'selected_pockets.tsv').read_text().splitlines()
    header = lines[0].split('\t')
    idx = {k: i for i, k in enumerate(header)}
    return [(parts[idx['alias']], ROOT / parts[idx['pocket_pdb']]) for parts in (line.split('\t') for line in lines[1:101])]

def prefix_for(alias):
    return alias[:4]

def gen_dir(out_dir):
    return out_dir / 'generate_ref'

def missing_indices(out_dir, alias):
    g = gen_dir(out_dir)
    prefix = prefix_for(alias)
    return [i for i in range(TARGET_PER_POCKET) if not (g / f'{prefix}_{i}.sdf').exists()]

def count_target_sdfs(out_dir, alias):
    return TARGET_PER_POCKET - len(missing_indices(out_dir, alias))

def run_temp(run, alias, src_pdb, attempt, request_n):
    temp_dir = TMP_ROOT / run['model'] / f'{alias}_attempt{attempt:03d}_{int(time.time())}'
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_pdb = temp_dir / f'{alias}_pocket10.pdb'
    shutil.copyfile(src_pdb, temp_pdb)
    log_dir = run['exp'] / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"fill_tmp_{run['model']}_{alias}_a{attempt:03d}_{int(time.time())}.log"
    cmd = BASE_ARGS + ['--pdb_path', str(temp_pdb), '--num_samples', str(request_n)] + run['args'] + ['--tag', f"fill_tmp_{run['tag_prefix']}_{alias}_a{attempt:03d}"]
    with log_path.open('w') as log:
        res = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    return res.returncode, temp_dir, log_path

def fill_one(run, alias, src_pdb):
    out_dir = run['exp'] / run['model'] / alias
    out_dir.mkdir(parents=True, exist_ok=True)
    orig_pdb = out_dir / f'{alias}_pocket10.pdb'
    if not orig_pdb.exists():
        shutil.copyfile(src_pdb, orig_pdb)
    gen_dir(out_dir).mkdir(parents=True, exist_ok=True)
    attempts = 0
    while missing_indices(out_dir, alias) and attempts < MAX_ATTEMPTS:
        miss = missing_indices(out_dir, alias)
        request_n = TARGET_PER_POCKET
        attempts += 1
        print(f"FILL_START model={run['model']} pocket={alias} missing={miss} request_n={request_n} attempt={attempts}", flush=True)
        rc, temp_dir, log_path = run_temp(run, alias, src_pdb, attempts, request_n)
        copied = 0
        candidates = sorted((temp_dir / 'generate_ref').glob('*.sdf')) if (temp_dir / 'generate_ref').exists() else []
        for i, candidate in zip(list(miss), candidates):
            dst = gen_dir(out_dir) / f'{prefix_for(alias)}_{i}.sdf'
            if not dst.exists():
                shutil.copyfile(candidate, dst)
                copied += 1
        print(f"FILL_DONE model={run['model']} pocket={alias} rc={rc} copied={copied} count={count_target_sdfs(out_dir, alias)} log={log_path}", flush=True)
    return missing_indices(out_dir, alias)

def main():
    pockets = selected_pockets()
    incomplete = []
    for run in RUNS:
        total_before = sum(count_target_sdfs(run['exp'] / run['model'] / alias, alias) for alias, _ in pockets)
        print(f"MODEL_START {run['model']} total_before={total_before} target=1000", flush=True)
        for alias, src_pdb in pockets:
            miss = missing_indices(run['exp'] / run['model'] / alias, alias)
            if miss:
                remaining = fill_one(run, alias, src_pdb)
                if remaining:
                    incomplete.append({'model': run['model'], 'pocket': alias, 'missing': remaining})
        total_after = sum(count_target_sdfs(run['exp'] / run['model'] / alias, alias) for alias, _ in pockets)
        print(f"MODEL_DONE {run['model']} total_after={total_after}", flush=True)
    out = ROOT / 'experiments/fill_valid100_to_1000_20260710_v2.summary.json'
    out.write_text(json.dumps({'finished_at': time.strftime('%F %T'), 'incomplete': incomplete}, indent=2))
    print(f"SUMMARY {out} incomplete={len(incomplete)}", flush=True)
    if incomplete:
        sys.exit(1)

if __name__ == '__main__':
    main()
