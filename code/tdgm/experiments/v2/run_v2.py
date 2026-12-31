import argparse, csv, json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path('/root/autodl-tmp/TDGM_v2_work')
PY = '/root/miniconda3/envs/mol/bin/python'
POCKETS = ROOT / 'experiments/v2/pockets_dev.tsv'
RUNS = Path(os.environ.get('V2_RUN_ROOT', str(ROOT / 'runs')))
STEP_NORM = os.environ.get('V2_STEP_NORM', '0.02')

ARMS = {
    'A0_pmdm':              dict(scale=0.0,  prior=0.0, proj='none',               schedule='uniform'),
    'A1_prior':             dict(scale=0.0,  prior=1.0, proj='none',               schedule='uniform'),
    'A2_raw':               dict(scale=1.0,  prior=1.0, proj='none',               schedule='uniform'),
    'A3_pocket':            dict(scale=1.0,  prior=1.0, proj='pocket',             schedule='uniform'),
    'A4_pocket_eq':         dict(scale=1.0,  prior=1.0, proj='pocket_equal_norm',  schedule='uniform'),
    'A5_conflict':          dict(scale=1.0,  prior=1.0, proj='conflict_safe',      schedule='uniform'),
    'A8_conflict_eq':       dict(scale=1.0,  prior=1.0, proj='conflict_safe_equal_norm', schedule='uniform'),
    'A6_conflict_eqbudget': dict(scale=1.0,  prior=1.0, proj='conflict_safe',      schedule='equal_budget'),
    'A7_conflict_window':   dict(scale=1.0,  prior=1.0, proj='conflict_safe',      schedule='window'),
    'A9_rigid':             dict(scale=1.0,  prior=1.0, proj='none',               schedule='uniform', rigid=True),
    'A10_rigid_conflict':   dict(scale=1.0,  prior=1.0, proj='conflict_safe',      schedule='uniform', rigid=True),
    'G0_T4': dict(scale=1.0, prior=0.005, proj='conflict_safe', schedule='window', window=(0.65,0.95), atom='train', prior_mode='train_log', step_norm=0.05, lambda_pl=8.0, bond_weight=0.0),
    'G1_center': dict(scale=1.0, prior=0.005, proj='conflict_safe', schedule='two_stage', place=(0.65,0.95), repair=(0.95,0.95), contact_weight=0.0, atom='train', prior_mode='train_log', step_norm=0.05, lambda_pl=8.0, bond_weight=0.0),
    'G2_contact_single': dict(scale=1.0, prior=0.005, proj='conflict_safe', schedule='two_stage', place=(0.65,0.95), repair=(0.95,0.95), contact_weight=1.0, atom='train', prior_mode='train_log', step_norm=0.05, lambda_pl=8.0, bond_weight=0.0),
    'G3_two_stage': dict(scale=1.0, prior=0.005, proj='conflict_safe', schedule='two_stage', place=(0.65,0.80), repair=(0.80,0.95), contact_weight=1.0, atom='train', prior_mode='train_log', step_norm=0.05, lambda_pl=8.0, bond_weight=0.0),
    'G4_two_stage_nonrigid': dict(scale=1.0, prior=0.005, proj='conflict_safe', schedule='two_stage', place=(0.65,0.80), repair=(0.80,0.95), contact_weight=1.0, placement_rigid=False, atom='train', prior_mode='train_log', step_norm=0.05, lambda_pl=8.0, bond_weight=0.0),
    'S0_fixed20':           dict(scale=0.0,  prior=0.0, proj='none', schedule='uniform', atom='fixed', prior_mode='none'),
    'S1_train':             dict(scale=0.0,  prior=0.0, proj='none', schedule='uniform', atom='train', prior_mode='none'),
    'S2_train_log':         dict(scale=0.0,  prior=0.01, proj='none', schedule='uniform', atom='train', prior_mode='train_log'),
    'S2_p003':              dict(scale=0.0,  prior=0.003, proj='none', schedule='uniform', atom='train', prior_mode='train_log'),
    'S2_p005':              dict(scale=0.0,  prior=0.005, proj='none', schedule='uniform', atom='train', prior_mode='train_log'),
    'S3_train_raw':         dict(scale=1.0,  prior=0.01, proj='none', schedule='uniform', atom='train', prior_mode='train_log'),
    'S4_train_conflict':    dict(scale=1.0,  prior=0.01, proj='conflict_safe', schedule='uniform', atom='train', prior_mode='train_log'),
    'S3_p005_raw':          dict(scale=1.0,  prior=0.005, proj='none', schedule='uniform', atom='train', prior_mode='train_log'),
    'S4_p005_conflict':     dict(scale=1.0,  prior=0.005, proj='conflict_safe', schedule='uniform', atom='train', prior_mode='train_log'),
    'V3_base':             dict(scale=1.0,  prior=0.005, proj='conflict_safe', schedule='uniform', atom='train', prior_mode='train_log', step_norm=0.05, lambda_pl=4.0),
    'V3_step10':           dict(scale=1.0,  prior=0.005, proj='conflict_safe', schedule='uniform', atom='train', prior_mode='train_log', step_norm=0.10, lambda_pl=4.0),
    'V3_pl8':              dict(scale=1.0,  prior=0.005, proj='conflict_safe', schedule='uniform', atom='train', prior_mode='train_log', step_norm=0.05, lambda_pl=8.0),
    'V3_step10_pl8':       dict(scale=1.0,  prior=0.005, proj='conflict_safe', schedule='uniform', atom='train', prior_mode='train_log', step_norm=0.10, lambda_pl=8.0),
    'V4_b1':               dict(scale=1.0,  prior=0.005, proj='conflict_safe', schedule='uniform', atom='train', prior_mode='train_log', step_norm=0.05, lambda_pl=8.0, bond_weight=1.0),
    'V4_b2':               dict(scale=1.0,  prior=0.005, proj='conflict_safe', schedule='uniform', atom='train', prior_mode='train_log', step_norm=0.05, lambda_pl=8.0, bond_weight=2.0),
    'V4_b4':               dict(scale=1.0,  prior=0.005, proj='conflict_safe', schedule='uniform', atom='train', prior_mode='train_log', step_norm=0.05, lambda_pl=8.0, bond_weight=4.0),
    'S6_eqbudget':         dict(scale=1.0,  prior=0.005, proj='conflict_safe', schedule='equal_budget', atom='train', prior_mode='train_log', step_norm=0.05, lambda_pl=4.0),
    'S7_window':           dict(scale=1.0,  prior=0.005, proj='conflict_safe', schedule='window', atom='train', prior_mode='train_log', step_norm=0.05, lambda_pl=4.0),
    'T0_prior':            dict(scale=0.0,  prior=0.005, proj='none', schedule='uniform', atom='train', prior_mode='train_log'),
    'T1_eq':               dict(scale=1.0,  prior=0.005, proj='conflict_safe', schedule='equal_budget', window=(0.65,0.95), atom='train', prior_mode='train_log', step_norm=0.05, lambda_pl=8.0, bond_weight=0.0),
    'T7_uniform_raw':      dict(scale=1.0,  prior=0.005, proj='none', schedule='equal_budget', window=(0.65,0.95), atom='train', prior_mode='train_log', step_norm=0.05, lambda_pl=8.0, bond_weight=0.0),
    'T4_late':             dict(scale=1.0,  prior=0.005, proj='conflict_safe', schedule='window', window=(0.65,0.95), atom='train', prior_mode='train_log', step_norm=0.05, lambda_pl=8.0, bond_weight=0.0),
    'T6_late_raw':         dict(scale=1.0,  prior=0.005, proj='none', schedule='window', window=(0.65,0.95), atom='train', prior_mode='train_log', step_norm=0.05, lambda_pl=8.0, bond_weight=0.0),
    'P_none':              dict(scale=0.0,  prior=0.005, proj='none', schedule='uniform', atom='train', prior_mode='train_log'),
    'P02':                 dict(scale=1.0,  prior=0.005, proj='conflict_safe', schedule='once', window=(0.2,0.2), atom='train', prior_mode='train_log', step_norm=0.05, lambda_pl=8.0, bond_weight=0.0),
    'P05':                 dict(scale=1.0,  prior=0.005, proj='conflict_safe', schedule='once', window=(0.5,0.5), atom='train', prior_mode='train_log', step_norm=0.05, lambda_pl=8.0, bond_weight=0.0),
    'P08':                 dict(scale=1.0,  prior=0.005, proj='conflict_safe', schedule='once', window=(0.8,0.8), atom='train', prior_mode='train_log', step_norm=0.05, lambda_pl=8.0, bond_weight=0.0),
    'Q02':                 dict(scale=1.0,  prior=0.005, proj='conflict_safe', schedule='once', window=(0.2,0.2), atom='train', prior_mode='train_log', step_norm=0.5, lambda_pl=8.0, bond_weight=0.0),
    'Q05':                 dict(scale=1.0,  prior=0.005, proj='conflict_safe', schedule='once', window=(0.5,0.5), atom='train', prior_mode='train_log', step_norm=0.5, lambda_pl=8.0, bond_weight=0.0),
    'Q08':                 dict(scale=1.0,  prior=0.005, proj='conflict_safe', schedule='once', window=(0.8,0.8), atom='train', prior_mode='train_log', step_norm=0.5, lambda_pl=8.0, bond_weight=0.0),
    'V5_c05':              dict(scale=1.0,  prior=0.005, proj='conflict_safe', schedule='uniform', atom='train', prior_mode='train_log', step_norm=0.05, lambda_pl=8.0, bond_weight=2.0, contact_weight=0.5),
    'V5_c1':               dict(scale=1.0,  prior=0.005, proj='conflict_safe', schedule='uniform', atom='train', prior_mode='train_log', step_norm=0.05, lambda_pl=8.0, bond_weight=2.0, contact_weight=1.0),
    'V6_tr010':           dict(scale=1.0,  prior=0.005, proj='conflict_safe', schedule='uniform', atom='train', prior_mode='train_log', step_norm=0.0, lambda_pl=8.0, bond_weight=2.0, trust_alpha=0.10),
    'V6_tr015':           dict(scale=1.0,  prior=0.005, proj='conflict_safe', schedule='uniform', atom='train', prior_mode='train_log', step_norm=0.0, lambda_pl=8.0, bond_weight=2.0, trust_alpha=0.15),
    'V6_tr020':           dict(scale=1.0,  prior=0.005, proj='conflict_safe', schedule='uniform', atom='train', prior_mode='train_log', step_norm=0.0, lambda_pl=8.0, bond_weight=2.0, trust_alpha=0.20),
    'V6_tr015_rigid':     dict(scale=1.0,  prior=0.005, proj='conflict_safe', schedule='uniform', atom='train', prior_mode='train_log', step_norm=0.0, lambda_pl=8.0, bond_weight=2.0, trust_alpha=0.15, rigid=True),
}

def load_pockets(limit, path=None):
    rows = list(csv.DictReader(open(path or POCKETS), delimiter='\t'))
    return rows[:limit] if limit else rows

def run_one(arm, row, seed, ns):
    cfg = ARMS[arm]
    out = RUNS / arm / row['alias'] / ('s%d' % seed)
    out.mkdir(parents=True, exist_ok=True)
    pdb = out / ('%s_pocket10.pdb' % row['alias'])
    if not pdb.exists():
        shutil.copyfile(row['pocket_pdb'], pdb)
    sdf_dir = out / 'generate_ref'
    have = len(list(sdf_dir.glob('*.sdf'))) if sdf_dir.exists() else 0
    if have >= ns:
        return dict(arm=arm, pocket=row['alias'], seed=seed, status='skip', sdf=have, sec=0.0)

    cmd = [PY, 'sample_for_pdb.py',
           '--pdb_path', str(pdb),
           '--ckpt', 'checkpoints/500.pt',
           '--num_samples', str(ns), '--batch_size', '1', '--num_atom', '20',
           '--save_sdf', 'True', '--n_steps', '100',
           '--sampling_type', 'generalized', '--eta', '1.0',
           '--grad_mode', 'projected', '--guidance_version', 'v2',
           '--guidance_scale', str(cfg['scale']),
           '--guidance_projection', cfg['proj'],
           '--v2_schedule', cfg['schedule'],
           '--v2_window_start', str(cfg.get('window',(0.5,0.8))[0]), '--v2_window_end', str(cfg.get('window',(0.5,0.8))[1]),
           '--lambda_clash', '2.0', '--lambda_pl_clash', str(cfg.get('lambda_pl','4.0')),
           '--lambda_pocket', '0.4', '--lambda_center', '0.5',
           '--guidance_norm_clip', '3.0',
           '--v2_step_norm', str(cfg.get('step_norm', STEP_NORM)),
           '--v2_bond_weight', str(cfg.get('bond_weight', 0.0)),
           '--v2_contact_weight', str(cfg.get('contact_weight', 0.0)),
           '--v2_trust_alpha', str(cfg.get('trust_alpha', 0.0)),
           '--v2_pocket_center', str(row['cx']), str(row['cy']), str(row['cz']),
           '--v2_window_place_start', str(cfg.get('place',(0.65,0.80))[0]),
           '--v2_window_place_end', str(cfg.get('place',(0.65,0.80))[1]),
           '--v2_window_repair_start', str(cfg.get('repair',(0.80,0.95))[0]),
           '--v2_window_repair_end', str(cfg.get('repair',(0.80,0.95))[1]),
           '--v2_placement_weight', str(cfg.get('placement_weight', 1.0)),
           '--v2_center_r0', str(cfg.get('center_r0', 2.0)),
           '--atom_prior_scale', str(cfg['prior']),
           '--atom_count_mode', cfg.get('atom','fixed'),
           '--prior_mode', cfg.get('prior_mode','heuristic'),
           '--seed', str(seed),
           '--tag', '%s_%s_s%d' % (arm, row['alias'], seed)]

    if cfg.get('rigid'):
        cmd.append('--v2_rigid')
    if cfg.get('placement_rigid', True) is False:
        cmd.append('--v2_placement_nonrigid')
    t0 = time.time()
    env = dict(os.environ)
    env['CUDA_VISIBLE_DEVICES'] = env.get('CUDA_VISIBLE_DEVICES', '0')
    env['PYTHONPATH'] = str(ROOT)
    with open(out / 'run.log', 'w') as f:
        p = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                           timeout=1800, env=env)
    have = len(list(sdf_dir.glob('*.sdf'))) if sdf_dir.exists() else 0
    return dict(arm=arm, pocket=row['alias'], seed=seed,
                status='ok' if p.returncode == 0 and have > 0 else 'fail',
                sdf=have, sec=round(time.time() - t0, 2), rc=p.returncode)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', default=','.join(ARMS.keys()))
    ap.add_argument('--pockets', type=int, default=0)
    ap.add_argument('--seeds', default='2021')
    ap.add_argument('--num-samples', type=int, default=3)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', default='experiments/v2/status.csv')
    ap.add_argument('--manifest', default=str(POCKETS))
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(',') if a.strip()]
    seeds = [int(s) for s in args.seeds.split(',') if s.strip()]
    pockets = load_pockets(args.pockets, args.manifest)
    jobs = [(a, r, s) for a in arms for r in pockets for s in seeds]
    print('jobs', len(jobs), 'arms', len(arms), 'pockets', len(pockets), 'seeds', seeds, flush=True)

    rows = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, a, r, s, args.num_samples) for a, r, s in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                rec = fut.result()
            except Exception as e:
                rec = dict(arm='?', pocket='?', seed=0, status='error', err=str(e), sdf=0, sec=0.0)
            rows.append(rec)
            print('[%d/%d] %s %s s%s %s sdf=%s %.1fs' % (
                i, len(futs), rec.get('arm'), rec.get('pocket'), rec.get('seed'),
                rec.get('status'), rec.get('sdf'), rec.get('sec', 0)), flush=True)

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)
    ok = sum(1 for r in rows if r.get('status') in ('ok', 'skip'))
    print('DONE ok=%d total=%d wall=%.1fs -> %s' % (ok, len(rows), time.time() - t0, out), flush=True)

if __name__ == '__main__':
    main()
