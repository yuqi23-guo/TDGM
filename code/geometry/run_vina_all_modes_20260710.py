from __future__ import annotations
import argparse, csv, os, re, subprocess, time
from multiprocessing import Pool
from pathlib import Path
from typing import Optional
from rdkit import Chem
import numpy as np

ROOT = Path('/root/autodl-tmp/PMDM')
OUT_ROOT = ROOT / 'experiments/valid100_all_models_1000_recalc_20260710/vina_all_modes'
METHODS = [
    ('pmdm_guidance0', ROOT/'experiments/pmdm_valid100_best10_20260705', 'pmdm_guidance0'),
    ('ms653_struct12', ROOT/'experiments/mixed_stage_valid100_best10_20260704', 'ms653_struct12'),
    ('plclash_lategeom_v1', ROOT/'experiments/opt_plclash_lategeom_valid100_best10_20260705', 'plclash_lategeom_v1'),
    ('hybrid_bindgeom_v1', ROOT/'experiments/hybrid_bindgeom_valid100_best10_20260706', 'hybrid_bindgeom_v1'),
]
FIELDS = ['method','config','pocket','ligand','sdf_path','score_only','score_only_status','local_only','local_only_status','dock','dock_status','elapsed_sec']

def load_mol(path: Path, sanitize=False):
    try:
        suppl = Chem.SDMolSupplier(str(path), sanitize=sanitize, removeHs=False)
        return suppl[0] if suppl and suppl[0] is not None else None
    except Exception:
        return None

def center_from_sdf(path: Path) -> Optional[np.ndarray]:
    mol = load_mol(path, sanitize=False)
    if mol is None or mol.GetNumConformers() == 0:
        return None
    return np.asarray(mol.GetConformer().GetPositions(), dtype=float).mean(axis=0)

def prepare_receptor(alias: str, pdb_path: Path) -> Optional[Path]:
    out_dir = OUT_ROOT / 'receptors'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pdbqt = out_dir / f'{alias}_receptor.pdbqt'
    if out_pdbqt.exists() and out_pdbqt.stat().st_size > 1000 and 'ROOT' not in out_pdbqt.read_text(errors='ignore'):
        return out_pdbqt
    cmd = ['obabel', str(pdb_path), '-O', str(out_pdbqt), '-xr', '-xc']
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
    except Exception:
        return None
    if out_pdbqt.exists() and out_pdbqt.stat().st_size > 1000 and 'ROOT' not in out_pdbqt.read_text(errors='ignore'):
        return out_pdbqt
    return None

def prepare_ligand(sdf_path: Path, out_pdbqt: Path) -> Optional[Path]:
    if out_pdbqt.exists() and out_pdbqt.stat().st_size > 100:
        return out_pdbqt
    out_pdbqt.parent.mkdir(parents=True, exist_ok=True)
    cmd = ['obabel', str(sdf_path), '-O', str(out_pdbqt)]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
    except Exception:
        return None
    return out_pdbqt if out_pdbqt.exists() and out_pdbqt.stat().st_size > 100 else None

def parse_vina_score(text: str) -> Optional[float]:
    for line in text.splitlines():
        m = re.search(r'Estimated Free Energy of Binding\s*:\s*([-+]?\d+(?:\.\d+)?)', line)
        if m:
            return float(m.group(1))
    for line in text.splitlines():
        parts = line.split()
        if parts and parts[0].isdigit() and len(parts) >= 2:
            try:
                return float(parts[1])
            except ValueError:
                pass
    m = re.search(r'Affinity:\s*([-+]?\d+(?:\.\d+)?)', text)
    return float(m.group(1)) if m else None

def run_vina_mode(base_cmd, log_path: Path, mode: str, out_path: Optional[Path] = None):
    cmd = list(base_cmd)
    if mode == 'score_only':
        cmd += ['--score_only']
    elif mode == 'local_only':
        cmd += ['--local_only']
        if out_path is not None:
            cmd += ['--out', str(out_path)]
    elif mode == 'dock':
        if out_path is not None:
            cmd += ['--out', str(out_path)]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        log_path.write_text('TIMEOUT\n')
        return '', 'timeout'
    except Exception as e:
        log_path.write_text(f'ERROR {e}\n')
        return '', 'error'
    log_path.write_text(res.stdout or '')
    if res.returncode != 0:
        return '', f'rc{res.returncode}'
    score = parse_vina_score(res.stdout or '')
    return (score if score is not None else ''), ('ok' if score is not None else 'parse_fail')

def build_tasks(limit: int = 0):
    tasks=[]
    for method, exp, config in METHODS:
        prop = exp / 'metrics/projection_properties_geometry.csv'
        with prop.open() as f:
            for row in csv.DictReader(f):
                if row.get('valid','1') not in ('1','1.0','True','true'):
                    continue
                if row.get('config') != config:
                    continue
                tasks.append((method, config, row['pocket'], row.get('ligand') or Path(row['path']).stem, Path(row['path'])))
    tasks.sort()
    return tasks[:limit] if limit else tasks

def done_keys(result_csv: Path):
    if not result_csv.exists():
        return set()
    out=set()
    with result_csv.open() as f:
        for r in csv.DictReader(f):
            if r.get('score_only_status') == 'ok' and r.get('local_only_status') == 'ok' and r.get('dock_status') == 'ok':
                out.add((r['method'], r['pocket'], r['ligand']))
    return out

def task_one(task):
    method, config, pocket, ligand, sdf_path = task
    t0 = time.time()
    center = center_from_sdf(sdf_path)
    if center is None:
        return {'method':method,'config':config,'pocket':pocket,'ligand':ligand,'sdf_path':str(sdf_path),'score_only':'','score_only_status':'center_fail','local_only':'','local_only_status':'center_fail','dock':'','dock_status':'center_fail','elapsed_sec':time.time()-t0}
    pocket_pdb = sdf_path.parents[1] / f'{pocket}_pocket10.pdb'
    receptor = prepare_receptor(pocket, pocket_pdb)
    if receptor is None:
        return {'method':method,'config':config,'pocket':pocket,'ligand':ligand,'sdf_path':str(sdf_path),'score_only':'','score_only_status':'receptor_fail','local_only':'','local_only_status':'receptor_fail','dock':'','dock_status':'receptor_fail','elapsed_sec':time.time()-t0}
    work_dir = OUT_ROOT / method / pocket
    work_dir.mkdir(parents=True, exist_ok=True)
    lig_pdbqt = prepare_ligand(sdf_path, work_dir / f'{ligand}.pdbqt')
    if lig_pdbqt is None:
        return {'method':method,'config':config,'pocket':pocket,'ligand':ligand,'sdf_path':str(sdf_path),'score_only':'','score_only_status':'ligand_fail','local_only':'','local_only_status':'ligand_fail','dock':'','dock_status':'ligand_fail','elapsed_sec':time.time()-t0}
    cx, cy, cz = center
    base_cmd = ['vina','--receptor',str(receptor),'--ligand',str(lig_pdbqt),'--center_x',f'{cx:.4f}','--center_y',f'{cy:.4f}','--center_z',f'{cz:.4f}','--size_x','22','--size_y','22','--size_z','22','--exhaustiveness','8','--num_modes','9','--cpu','1']
    score_only, st_score = run_vina_mode(base_cmd, work_dir / f'{ligand}_score_only_stdout.txt', 'score_only')
    local, st_local = run_vina_mode(base_cmd, work_dir / f'{ligand}_local_only_stdout.txt', 'local_only', work_dir / f'{ligand}_local_only.pdbqt')
    dock, st_dock = run_vina_mode(base_cmd, work_dir / f'{ligand}_dock_stdout.txt', 'dock', work_dir / f'{ligand}_dock.pdbqt')
    return {'method':method,'config':config,'pocket':pocket,'ligand':ligand,'sdf_path':str(sdf_path),'score_only':score_only,'score_only_status':st_score,'local_only':local,'local_only_status':st_local,'dock':dock,'dock_status':st_dock,'elapsed_sec':time.time()-t0}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--processes', type=int, default=10)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--force', action='store_true')
    args=ap.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    result_csv = OUT_ROOT / 'vina_all_modes_results.csv'
    tasks = build_tasks(args.limit)
    done = set() if args.force else done_keys(result_csv)
    tasks = [t for t in tasks if (t[0], t[2], t[3]) not in done]
    mode = 'w' if args.force or not result_csv.exists() else 'a'
    print(f'TASKS {len(tasks)} done={len(done)} result={result_csv}', flush=True)
    with result_csv.open(mode, newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if mode == 'w':
            writer.writeheader()
        count=0
        with Pool(processes=args.processes) as pool:
            for row in pool.imap_unordered(task_one, tasks):
                writer.writerow(row); f.flush()
                count += 1
                if count % 25 == 0 or count == len(tasks):
                    print(f'progress {count}/{len(tasks)} elapsed_rows_last={row["elapsed_sec"]:.1f}', flush=True)
    print('DONE', result_csv, flush=True)

if __name__ == '__main__':
    main()
