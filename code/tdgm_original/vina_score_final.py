import os, sys, glob, time, subprocess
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

def run_cmd(cmd, timeout=30):
    """安全执行命令"""
    try:
        result = subprocess.run(cmd, shell=True, timeout=timeout,
                               capture_output=True, text=True)
        return result.returncode == 0, result.stderr[:200]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, str(e)

def process_ligand(sdf_file, pdbqt_file):
    """准备配体pdbqt，先写sdf再转"""
    if os.path.exists(pdbqt_file) and os.path.getsize(pdbqt_file) > 50:
        return True
    
    # 先用obabel测试
    ok, err = run_cmd(f"obabel {sdf_file} -O {pdbqt_file} --gen3d 2>&1", timeout=20)
    if ok and os.path.exists(pdbqt_file) and os.path.getsize(pdbqt_file) > 50:
        return True
    
    return False

def run_vina(receptor_pdbqt, ligand_pdbqt, center, out_dir, lig_name):
    cx, cy, cz = center
    docked_pdbqt = os.path.join(out_dir, f"{lig_name}_docked.pdbqt")
    log_file = os.path.join(out_dir, f"{lig_name}_log.txt")
    
    cmd = (f"{VINA} --receptor {receptor_pdbqt} --ligand {ligand_pdbqt} "
           f"--center_x {cx:.4f} --center_y {cy:.4f} --center_z {cz:.4f} "
           f"--size_x 22 --size_y 22 --size_z 22 --exhaustiveness 8 "
           f"--out {docked_pdbqt} --log {log_file} --cpu 1 2>&1")
    
    ok, _ = run_cmd(cmd, timeout=60)
    if not ok:
        return None
    
    if not os.path.exists(log_file) or os.path.getsize(log_file) == 0:
        return None
    
    try:
        with open(log_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and line[0].isdigit():
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1])
    except:
        pass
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

def main():
    start = time.time()
    print("=" * 60)
    print("批量Vina打分 - 5个口袋 200个分子 (串行模式)")
    print("=" * 60)
    
    # 检查受体pdbqt
    receptor_pdbqts = {}
    for name in POCKETS:
        pdbqt = os.path.join(OUT_DIR, f"{name}_receptor.pdbqt")
        if os.path.exists(pdbqt) and os.path.getsize(pdbqt) > 1000:
            receptor_pdbqts[name] = pdbqt
            print(f"  ✅ {name} 受体就绪 ({os.path.getsize(pdbqt)//1024} KB)")
        else:
            print(f"  ❌ {name} 受体缺失")
    
    if not receptor_pdbqts:
        print("没有可用的受体，退出")
        return
    
    # 创建结果列表
    all_results = []
    total = sum(len(glob.glob(os.path.join(d, "*.sdf"))) for d in POCKETS.values())
    processed = 0
    success = 0
    
    for pocket_name, sdf_dir in POCKETS.items():
        if pocket_name not in receptor_pdbqts:
            continue
        
        sdf_files = sorted(glob.glob(os.path.join(sdf_dir, "*.sdf")))
        receptor_pdbqt = receptor_pdbqts[pocket_name]
        
        print(f"\n--- {pocket_name} ({len(sdf_files)}个分子) ---")
        
        for sdf_file in sdf_files:
            lig_name = Path(sdf_file).stem
            processed += 1
            
            # 获取中心
            center = get_center_from_sdf(sdf_file)
            if center is None:
                all_results.append((pocket_name, lig_name, None))
                print(f"  [{processed}/{total}] {lig_name}: ❌ 无坐标", flush=True)
                continue
            
            # 准备配体
            out_dir = os.path.join(OUT_DIR, pocket_name)
            os.makedirs(out_dir, exist_ok=True)
            lig_pdbqt = os.path.join(out_dir, f"{lig_name}.pdbqt")
            
            if not process_ligand(sdf_file, lig_pdbqt):
                all_results.append((pocket_name, lig_name, None))
                print(f"  [{processed}/{total}] {lig_name}: ❌ obabel失败", flush=True)
                continue
            
            # 跑vina
            score = run_vina(receptor_pdbqt, lig_pdbqt, center, out_dir, lig_name)
            all_results.append((pocket_name, lig_name, score))
            
            if score is not None:
                success += 1
                print(f"  [{processed}/{total}] {lig_name}: {score:.2f}", flush=True)
            else:
                print(f"  [{processed}/{total}] {lig_name}: ❌ vina失败", flush=True)
    
    # 汇总结果
    print("\n" + "=" * 60)
    print("Vina 打分结果汇总")
    print("=" * 60)
    
    pocket_scores = {name: [] for name in POCKETS}
    for pocket_name, lig_name, score in all_results:
        if score is not None:
            pocket_scores[pocket_name].append(score)
    
    for name in POCKETS:
        scores = pocket_scores[name]
        if scores:
            print(f"\n{name}: {len(scores)}/40 有效")
            print(f"  均值: {np.mean(scores):.3f}")
            print(f"  中位: {np.median(scores):.3f}")
            print(f"  最佳: {np.min(scores):.3f}")
            print(f"  最差: {np.max(scores):.3f}")
            print(f"  标准差: {np.std(scores):.3f}")
        else:
            print(f"\n{name}: 0/40 有效 ❌")
    
    all_scores = [s for _, _, s in all_results if s is not None]
    if all_scores:
        print(f"\n{'=' * 60}")
        print(f"全部 {len(all_scores)} 个分子:")
        print(f"  均值: {np.mean(all_scores):.3f}")
        print(f"  中位: {np.median(all_scores):.3f}")
        print(f"  最佳: {np.min(all_scores):.3f}  最差: {np.max(all_scores):.3f}")
        print(f"  标准差: {np.std(all_scores):.3f}")
    
    # 保存CSV
    import pandas as pd
    rows = [{'pocket': p, 'ligand': l, 'vina_score': s} for p, l, s in all_results]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, 'vina_scores_all.csv'), index=False)
    print(f"\n结果保存: {os.path.join(OUT_DIR, 'vina_scores_all.csv')}")
    
    t = time.time() - start
    print(f"总用时: {t:.1f}s ({t/60:.1f}min)")

if __name__ == '__main__':
    for cmd in ['vina', 'obabel']:
        ret = subprocess.run(f"which {cmd}", shell=True, capture_output=True)
        if ret.returncode != 0:
            print(f"❌ 缺少: {cmd}")
            sys.exit(1)
    main()
