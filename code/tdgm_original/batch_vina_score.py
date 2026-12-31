import os, sys, glob
import multiprocessing as mp
from pathlib import Path
from rdkit import Chem
import numpy as np
import subprocess
import tempfile
import time

# 5个口袋的配置
POCKET_CONFIGS = [
    {
        "name": "2o98",
        "pocket_dir": "data/crossdocked_pocket10/1433C_TOBAC_1_256_0",
        "pdb_file": "data/crossdocked_pocket10/1433C_TOBAC_1_256_0/2o98_B_rec_2o98_fsc_lig_tt_docked_0_pocket10.pdb",
        "gen_dir": "data/crossdocked_pocket10/1433C_TOBAC_1_256_0/generate_ref",
    },
    {
        "name": "4bfm",
        "pocket_dir": "data/crossdocked_pocket10/MELK_HUMAN_2_336_0",
        "pdb_file": "data/crossdocked_pocket10/MELK_HUMAN_2_336_0/4bfm_A_rec_4bfm_anp_lig_tt_docked_0_pocket10.pdb",
        "gen_dir": "data/crossdocked_pocket10/MELK_HUMAN_2_336_0/generate_ref",
    },
    {
        "name": "3u85",
        "pocket_dir": "data/crossdocked_pocket10/MEN1_HUMAN_1_602_0",
        "pdb_file": "data/crossdocked_pocket10/MEN1_HUMAN_1_602_0/3u85_A_rec_4og8_tbf_lig_tt_min_0_pocket10.pdb",
        "gen_dir": "data/crossdocked_pocket10/MEN1_HUMAN_1_602_0/generate_ref",
    },
    {
        "name": "2p0c",
        "pocket_dir": "data/crossdocked_pocket10/MERTK_HUMAN_570_864_0",
        "pdb_file": "data/crossdocked_pocket10/MERTK_HUMAN_570_864_0/2p0c_A_rec_2p0c_anp_lig_tt_min_0_pocket10.pdb",
        "gen_dir": "data/crossdocked_pocket10/MERTK_HUMAN_570_864_0/generate_ref",
    },
    {
        "name": "1r0p",
        "pocket_dir": "data/crossdocked_pocket10/MET_HUMAN_1048_1351_0",
        "pdb_file": "data/crossdocked_pocket10/MET_HUMAN_1048_1351_0/1r0p_A_rec_1r0p_ksa_lig_tt_docked_0_pocket10.pdb",
        "gen_dir": "data/crossdocked_pocket10/MET_HUMAN_1048_1351_0/generate_ref",
    },
]

VINA_BIN = "vina"
OUT_DIR = "vina_scores"
os.makedirs(OUT_DIR, exist_ok=True)


def prepare_receptor_pdbqt(pdb_file, out_pdbqt):
    """用obabel将pdb转为pdbqt"""
    if os.path.exists(out_pdbqt) and os.path.getsize(out_pdbqt) > 0:
        return out_pdbqt
    cmd = f"obabel {pdb_file} -O {out_pdbqt} --gen3d"
    subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if os.path.exists(out_pdbqt) and os.path.getsize(out_pdbqt) > 0:
        return out_pdbqt
    return None


def prepare_ligand_pdbqt(sdf_file, out_pdbqt):
    """将sdf转为pdbqt"""
    if os.path.exists(out_pdbqt) and os.path.getsize(out_pdbqt) > 0:
        return out_pdbqt
    cmd = f"obabel {sdf_file} -O {out_pdbqt} --gen3d"
    subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if os.path.exists(out_pdbqt) and os.path.getsize(out_pdbqt) > 0:
        return out_pdbqt
    return None


def run_vina_score(receptor_pdbqt, ligand_pdbqt, pocket_name, ligand_name):
    """运行vina打分"""
    out_dir = os.path.join(OUT_DIR, pocket_name)
    os.makedirs(out_dir, exist_ok=True)

    out_pdbqt = os.path.join(out_dir, f"{ligand_name}_docked.pdbqt")
    out_log = os.path.join(out_dir, f"{ligand_name}_log.txt")

    # 从配体获取中心坐标
    mol = Chem.MolFromPDBQTFile(ligand_pdbqt)
    if mol is None:
        # 尝试从原始的sdf获取
        sdf_file = os.path.join(POCKET_CONFIGS[0]['gen_dir'] if pocket_name == '2o98' else None, f"{ligand_name}.sdf")
        return None

    # 使用mol的坐标计算中心
    try:
        mol_pdbqt = next(Chem.SDMolSupplier(ligand_pdbqt.replace('.pdbqt', '.sdf') if False else None, sanitize=False))
        conf = mol.GetConformer()
        pos = conf.GetPositions()
        cx, cy, cz = pos.mean(0)
    except:
        return None

    # 运行vina (只用打分模式)
    cmd = (
        f"{VINA_BIN} --receptor {receptor_pdbqt} "
        f"--ligand {ligand_pdbqt} "
        f"--center_x {cx:.4f} --center_y {cy:.4f} --center_z {cz:.4f} "
        f"--size_x 20 --size_y 20 --size_z 20 "
        f"--exhaustiveness 8 "
        f"--out {out_pdbqt} "
        f"--log {out_log} "
        f"--cpu 1"
    )

    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)

    # 提取分数
    score = None
    if os.path.exists(out_log):
        with open(out_log, 'r') as f:
            for line in f:
                if line.strip().startswith('1') and '    ' in line:
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        try:
                            score = float(parts[1])
                        except:
                            pass
    
    return score


def score_single_molecule(args):
    """为单个分子打分"""
    sdf_file, pocket_name, pocket_dir = args
    
    # 提取配体名称
    ligand_name = os.path.basename(sdf_file).replace('.sdf', '')
    
    # 准备receptor pdbqt
    pocket_config = [c for c in POCKET_CONFIGS if c['name'] == pocket_name][0]
    receptor_pdbqt = os.path.join(OUT_DIR, f"{pocket_name}_receptor.pdbqt")
    
    # 准备配体pdbqt
    ligand_pdbqt = os.path.join(OUT_DIR, pocket_name, f"{ligand_name}.pdbqt")
    
    try:
        # 转配体为pdbqt
        result = subprocess.run(
            f"obabel {sdf_file} -O {ligand_pdbqt} --gen3d",
            shell=True, capture_output=True, text=True, timeout=30
        )
        
        if not os.path.exists(ligand_pdbqt) or os.path.getsize(ligand_pdbqt) == 0:
            return pocket_name, ligand_name, None
        
        # 获取分子中心坐标
        mol = Chem.SDMolSupplier(sdf_file, sanitize=False)[0]
        if mol is None:
            return pocket_name, ligand_name, None
        
        conf = mol.GetConformer()
        pos = conf.GetPositions()
        cx, cy, cz = pos.mean(0)
        
        # 运行vina
        out_pdbqt = os.path.join(OUT_DIR, pocket_name, f"{ligand_name}_docked.pdbqt")
        log_file = os.path.join(OUT_DIR, pocket_name, f"{ligand_name}_log.txt")
        
        cmd = (
            f"{VINA_BIN} --receptor {receptor_pdbqt} "
            f"--ligand {ligand_pdbqt} "
            f"--center_x {cx:.4f} --center_y {cy:.4f} --center_z {cz:.4f} "
            f"--size_x 20 --size_y 20 --size_z 20 "
            f"--exhaustiveness 8 "
            f"--out {out_pdbqt} "
            f"--log {log_file} "
            f"--cpu 1"
        )
        
        subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
        
        # 提取分数
        score = None
        if os.path.exists(log_file) and os.path.getsize(log_file) > 0:
            with open(log_file, 'r') as f:
                for line in f:
                    if ' ' in line.strip():
                        parts = line.strip().split()
                        if len(parts) >= 2 and parts[0].isdigit():
                            try:
                                score = float(parts[1])
                            except:
                                pass
        
        return pocket_name, ligand_name, score
        
    except Exception as e:
        return pocket_name, ligand_name, None


def main():
    start_time = time.time()
    
    # 第一步：准备所有receptor的pdbqt
    print("=" * 50)
    print("第一步：准备受体 PDBQT 文件")
    print("=" * 50)
    
    receptor_pdbqts = {}
    for config in POCKET_CONFIGS:
        receptor_pdbqt = os.path.join(OUT_DIR, f"{config['name']}_receptor.pdbqt")
        print(f"  准备 {config['name']} 受体的pdbqt...")
        result = subprocess.run(
            f"obabel {config['pdb_file']} -O {receptor_pdbqt} --gen3d",
            shell=True, capture_output=True, text=True, timeout=60
        )
        if os.path.exists(receptor_pdbqt) and os.path.getsize(receptor_pdbqt) > 0:
            receptor_pdbqts[config['name']] = receptor_pdbqt
            print(f"    ✅ {receptor_pdbqt} ({os.path.getsize(receptor_pdbqt)} bytes)")
        else:
            print(f"    ❌ 失败: {result.stderr[:200]}")
            return
    
    # 第二步：准备所有分子任务
    print("\n" + "=" * 50)
    print("第二步：批量Vina打分")
    print("=" * 50)
    
    tasks = []
    for config in POCKET_CONFIGS:
        sdf_files = sorted(glob.glob(os.path.join(config['gen_dir'], "*.sdf")))
        print(f"  {config['name']}: {len(sdf_files)} 个SDF文件")
        for sdf_file in sdf_files:
            tasks.append((sdf_file, config['name'], config['pocket_dir']))
    
    print(f"\n总任务数: {len(tasks)}")
    
    # 多进程运行
    pool = mp.Pool(processes=4)
    results = pool.map(score_single_molecule, tasks)
    pool.close()
    pool.join()
    
    # 整理结果
    score_dict = {}
    for pocket_name, ligand_name, score in results:
        if score is not None:
            if pocket_name not in score_dict:
                score_dict[pocket_name] = []
            score_dict[pocket_name].append(score)
    
    # 输出结果
    print("\n" + "=" * 50)
    print("Vina 打分结果")
    print("=" * 50)
    
    all_scores = []
    for config in POCKET_CONFIGS:
        scores = score_dict.get(config['name'], [])
        all_scores.extend(scores)
        if scores:
            print(f"\n{config['name']}:")
            print(f"  分子数: {len(scores)}")
            print(f"  平均分: {np.mean(scores):.4f}")
            print(f"  最好分: {np.min(scores):.4f}")
            print(f"  最差分: {np.max(scores):.4f}")
            print(f"  标准差: {np.std(scores):.4f}")
        else:
            print(f"\n{config['name']}: ❌ 无有效分数")
    
    if all_scores:
        print(f"\n{'=' * 50}")
        print(f"全部 {len(all_scores)} 个分子总统计:")
        print(f"  平均Vina Score: {np.mean(all_scores):.4f}")
        print(f"  最佳Vina Score: {np.min(all_scores):.4f}")
        print(f"  最差Vina Score: {np.max(all_scores):.4f}")
        print(f"  标准差: {np.std(all_scores):.4f}")
    
    elapsed = time.time() - start_time
    print(f"\n总用时: {elapsed:.1f} 秒 ({elapsed/60:.1f} 分钟)")
    
    # 保存结果到CSV
    results_list = []
    for pocket_name, ligand_name, score in results:
        results_list.append({
            'pocket': pocket_name,
            'ligand': ligand_name,
            'vina_score': score
        })
    
    import pandas as pd
    df = pd.DataFrame(results_list)
    df.to_csv(os.path.join(OUT_DIR, 'vina_scores_all.csv'), index=False)
    print(f"\n结果已保存到: {os.path.join(OUT_DIR, 'vina_scores_all.csv')}")


if __name__ == '__main__':
    # 检查vina和obabel是否可用
    for cmd in ['vina', 'obabel']:
        ret = subprocess.run(f"which {cmd}", shell=True, capture_output=True, text=True)
        if ret.returncode != 0:
            print(f"❌ {cmd} 未安装，请先安装")
            sys.exit(1)
        else:
            print(f"✅ {cmd}: {ret.stdout.strip()}")
    
    main()
