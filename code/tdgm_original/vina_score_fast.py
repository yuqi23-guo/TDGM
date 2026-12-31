import os, sys, glob, time, subprocess
import multiprocessing as mp
from pathlib import Path
import numpy as np
from rdkit import Chem

POCKETS = {
    "2o98": "data/crossdocked_pocket10/1433C_TOBAC_1_256_0/generate_ref",
    "4bfm": "data/crossdocked_pocket10/MELK_HUMAN_2_336_0/generate_ref",
    "3u85": "data/crossdocked_pocket10/MEN1_HUMAN_1_602_0/generate_ref",
    "2p0c": "data/crossdocked_pocket10/MERTK_HUMAN_570_864_0/generate_ref",
    "1r0p": "data/crossdocked_pocket10/MET_HUMAN_1048_1351_0/generate_ref",
}

OUT_DIR = "vina_scores"
VINA = "vina"

def prepare_ligand(sdf_file, out_pdbqt):
    if os.path.exists(out_pdbqt) and os.path.getsize(out_pdbqt) > 100:
        return out_pdbqt
    cmd = f"obabel {sdf_file} -O {out_pdbqt} --gen3d 2>/dev/null"
    subprocess.run(cmd, shell=True, timeout=15)
    if os.path.exists(out_pdbqt) and os.path.getsize(out_pdbqt) > 100:
        return out_pdbqt
    return None

def get_center_from_sdf(sdf_file):
    try:
        mol = Chem.SDMolSupplier(sdf_file, sanitize=False)[0]
        if mol is None or mol.GetNumConformers() == 0:
            return None
        pos = mol.GetConformer().GetPositions()
        return pos.mean(0)
    except:
        return None

def process_one(args):
    """处理一个分子"""
    sdf_file, pocket_name, receptor_pdbqt = args
    lig_name = Path(sdf_file).stem
    
    center = get_center_from_sdf(sdf_file)
    if center is None:
        return pocket_name, lig_name, None
    
    out_dir = os.path.join(OUT_DIR, pocket_name)
    os.makedirs(out_dir, exist_ok=True)
    lig_pdbqt = os.path.join(out_dir, f"{lig_name}.pdbqt")
    
    if not prepare_ligand(sdf_file, lig_pdbqt):
        return pocket_name, lig_name, None
    
    # Run vina
    docked_pdbqt = os.path.join(out_dir, f"{lig_name}_docked.pdbqt")
    log_file = os.path.join(out_dir, f"{lig_name}_log.txt")
    
    cx, cy, cz = center
    cmd = (f"{VINA} --receptor {receptor_pdbqt} --ligand {lig_pdbqt} "
           f"--center_x {cx:.4f} --center_y {cy:.4f} --center_z {cz:.4f} "
           f"--size_x 22 --size_y 22 --size_z 22 --exhaustiveness 8 "
           f"--out {docked_pdbqt} --log {log_file} --cpu 1 2>/dev/null")
    
    try:
        subprocess.run(cmd, shell=True, timeout=60)
    except:
        return pocket_name, lig_name, None
    
    # Parse score
    if not os.path.exists(log_file) or os.path.getsize(log_file) == 0:
        return pocket_name, lig_name, None
    
    with open(log_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line and line[0].isdigit():
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        score = float(parts[1])
                        return pocket_name, lig_name, score
                    except:
                        pass
    return pocket_name, lig_name, None

def main():
    start = time.time()
    print("=" * 50)
    print("批量Vina打分 - 5个口袋 200个分子")
    print("=" * 50)
    
    # 检查受体pdbqt
    receptor_pdbqts = {}
    for name in POCKETS:
        pdbqt = os.path.join(OUT_DIR, f"{name}_receptor.pdbqt")
        if os.path.exists(pdbqt) and os.path.getsize(pdbqt) > 1000:
            receptor_pdbqts[name] = pdbqt
            print(f"✅ {name} 受体就绪 ({os.path.getsize(pdbqt)//1024} KB)")
        else:
            print(f"❌ {name} 受体缺失")
    
    if not receptor_pdbqts:
        print("所有受体缺失，退出")
        return
    
    # 准备任务
    print("\n准备分子任务...")
    tasks = []
    for name, sdf_dir in POCKETS.items():
        if name not in receptor_pdbqts:
            continue
        sdf_files = sorted(glob.glob(os.path.join(sdf_dir, "*.sdf")))
        print(f"  {name}: {len(sdf_files)} 个分子")
        for sdf in sdf_files:
            tasks.append((sdf, name, receptor_pdbqts[name]))
    
    print(f"\n总任务数: {len(tasks)}")
    
    # 运行打分
    print("\n运行Vina打分 (4进程并行)...")
    pool = mp.Pool(processes=4)
    results = []
    try:
        for i, res in enumerate(pool.imap_unordered(process_one, tasks), 1):
            results.append(res)
            if i % 10 == 0:
                valid = sum(1 for _, _, s in results if s is not None)
                print(f"  进度: {i}/{len(tasks)} (有效: {valid})", flush=True)
    finally:
        pool.close()
        pool.join()
    
    # 汇总结果
    print("\n" + "=" * 50)
    print("Vina 打分结果")
    print("=" * 50)
    
    pocket_scores = {name: [] for name in POCKETS}
    for pocket_name, lig_name, score in results:
        if score is not None:
            pocket_scores[pocket_name].append(score)
    
    all_scores = []
    for name in POCKETS:
        scores = pocket_scores.get(name, [])
        all_scores.extend(scores)
        if scores:
            print(f"\n{name}: {len(scores)}/40 有效")
            print(f"  均值: {np.mean(scores):.3f}  最佳: {np.min(scores):.3f}  最差: {np.max(scores):.3f}  std: {np.std(scores):.3f}")
        else:
            print(f"\n{name}: 0/40 有效 ❌")
    
    if all_scores:
        print(f"\n{'=' * 50}")
        print(f"全部 {len(all_scores)} 个分子:")
        print(f"  均值: {np.mean(all_scores):.3f}")
        print(f"  最佳: {np.min(all_scores):.3f}")
        print(f"  最差: {np.max(all_scores):.3f}")
        print(f"  标准差: {np.std(all_scores):.3f}")
    
    # 保存结果
    import pandas as pd
    rows = [{'pocket': p, 'ligand': l, 'vina_score': s} for p, l, s in results]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, 'vina_scores_all.csv'), index=False)
    print(f"\n结果保存到: {os.path.join(OUT_DIR, 'vina_scores_all.csv')}")
    
    t = time.time() - start
    print(f"总用时: {t:.1f}s ({t/60:.1f}min)")

if __name__ == '__main__':
    for cmd in ['vina', 'obabel']:
        ret = subprocess.run(f"which {cmd}", shell=True, capture_output=True)
        if ret.returncode != 0:
            print(f"❌ 缺少: {cmd}")
            sys.exit(1)
    main()
