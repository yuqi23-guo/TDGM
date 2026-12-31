from rdkit import Chem
from rdkit.Chem import Descriptors, QED, Lipinski, AllChem, DataStructs
import os
import glob
import pandas as pd
import numpy as np

# SA Score 支持
try:
    from rdkit.Chem import RDConfig
    import sys as python_sys
    python_sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
    import sascorer
    SA_AVAILABLE = True
except Exception:
    SA_AVAILABLE = False
    print("SA Score 模块未找到，将跳过 SA 计算")

# 这五个目录对应你刚才 guidance 生成的五个口袋
POCKET_DIRS = {
    "2o98": "data/crossdocked_pocket10/1433C_TOBAC_1_256_0/generate_ref",
    "4bfm": "data/crossdocked_pocket10/MELK_HUMAN_2_336_0/generate_ref",
    "3u85": "data/crossdocked_pocket10/MEN1_HUMAN_1_602_0/generate_ref",
    "2p0c": "data/crossdocked_pocket10/MERTK_HUMAN_570_864_0/generate_ref",
    "1r0p": "data/crossdocked_pocket10/MET_HUMAN_1048_1351_0/generate_ref",
}

OUT_DIR = "evaluation_guidance_results"
os.makedirs(OUT_DIR, exist_ok=True)

def get_vina_score_from_props(mol):
    """
    如果 SDF 里已经写入 vina / vina_score / affinity 等属性，就读取；
    如果没有，返回 None。
    真正重新 docking 的 VinaScore 需要 receptor.pdbqt + ligand.pdbqt。
    """
    possible_keys = [
        "vina_score", "VinaScore", "vina", "VINA",
        "affinity", "Affinity", "docking_score", "DockingScore"
    ]
    for key in possible_keys:
        if mol.HasProp(key):
            try:
                return float(mol.GetProp(key))
            except Exception:
                return mol.GetProp(key)
    return None

def calc_lipinski_count(mol, logp):
    return sum([
        Lipinski.NumHDonors(mol) <= 5,
        Lipinski.NumHAcceptors(mol) <= 10,
        Descriptors.MolWt(mol) <= 500,
        logp <= 5,
        Lipinski.NumRotatableBonds(mol) <= 10
    ])

def calc_diversity(mols):
    if len(mols) < 2:
        return None, None, []

    fps = []
    for mol in mols:
        try:
            fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048))
        except Exception:
            pass

    if len(fps) < 2:
        return None, None, []

    sims = []
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            sims.append(DataStructs.TanimotoSimilarity(fps[i], fps[j]))

    avg_sim = float(np.mean(sims))
    diversity = 1.0 - avg_sim
    return avg_sim, diversity, sims

all_rows = []
all_valid_mols = []
summary_rows = []

for pocket, folder in POCKET_DIRS.items():
    sdf_files = sorted(glob.glob(os.path.join(folder, f"{pocket}_*.sdf")))

    print(f"\n=== {pocket} ===")
    print(f"目录: {folder}")
    print(f"找到 SDF 文件数: {len(sdf_files)}")

    pocket_rows = []
    pocket_valid_mols = []
    invalid_count = 0

    for sdf_file in sdf_files:
        suppl = Chem.SDMolSupplier(sdf_file, sanitize=True, removeHs=False)

        file_has_valid = False
        for mol_idx, mol in enumerate(suppl):
            if mol is None:
                invalid_count += 1
                continue

            file_has_valid = True

            try:
                smiles = Chem.MolToSmiles(mol)
                qed = QED.qed(mol)
                logp = Descriptors.MolLogP(mol)
                mw = Descriptors.MolWt(mol)
                hba = Lipinski.NumHAcceptors(mol)
                hbd = Lipinski.NumHDonors(mol)
                rot_bonds = Lipinski.NumRotatableBonds(mol)
                lipinski = calc_lipinski_count(mol, logp)
                sa_score = sascorer.calculateScore(mol) if SA_AVAILABLE else None
                vina_score = get_vina_score_from_props(mol)

                row = {
                    "pocket": pocket,
                    "filename": os.path.basename(sdf_file),
                    "mol_index": mol_idx,
                    "valid": True,
                    "smiles": smiles,
                    "VinaScore": vina_score,
                    "QED": round(qed, 4),
                    "LogP": round(logp, 4),
                    "SA_Score": round(sa_score, 4) if sa_score is not None else None,
                    "Lipinski": lipinski,
                    "MW": round(mw, 4),
                    "HBA": hba,
                    "HBD": hbd,
                    "RotBonds": rot_bonds,
                }

                pocket_rows.append(row)
                all_rows.append(row)
                pocket_valid_mols.append(mol)
                all_valid_mols.append(mol)

            except Exception as e:
                invalid_count += 1

        if not file_has_valid:
            pass

    pocket_df = pd.DataFrame(pocket_rows)
    pocket_csv = os.path.join(OUT_DIR, f"{pocket}_guidance_properties.csv")
    pocket_df.to_csv(pocket_csv, index=False)

    avg_sim, diversity, sims = calc_diversity(pocket_valid_mols)

    if len(pocket_df) > 0:
        summary = {
            "pocket": pocket,
            "valid_mols": len(pocket_df),
            "invalid_mols": invalid_count,
            "QED_mean": pocket_df["QED"].mean(),
            "QED_min": pocket_df["QED"].min(),
            "QED_max": pocket_df["QED"].max(),
            "LogP_mean": pocket_df["LogP"].mean(),
            "LogP_min": pocket_df["LogP"].min(),
            "LogP_max": pocket_df["LogP"].max(),
            "SA_Score_mean": pocket_df["SA_Score"].mean() if SA_AVAILABLE else None,
            "Lipinski_mean": pocket_df["Lipinski"].mean(),
            "Lipinski_pass_rate_ge4": (pocket_df["Lipinski"] >= 4).mean() * 100,
            "Avg_Tanimoto": avg_sim,
            "Diversity": diversity,
            "VinaScore_mean": pocket_df["VinaScore"].dropna().mean() if pocket_df["VinaScore"].notna().any() else None,
        }
    else:
        summary = {
            "pocket": pocket,
            "valid_mols": 0,
            "invalid_mols": invalid_count,
            "QED_mean": None,
            "QED_min": None,
            "QED_max": None,
            "LogP_mean": None,
            "LogP_min": None,
            "LogP_max": None,
            "SA_Score_mean": None,
            "Lipinski_mean": None,
            "Lipinski_pass_rate_ge4": None,
            "Avg_Tanimoto": None,
            "Diversity": None,
            "VinaScore_mean": None,
        }

    summary_rows.append(summary)

    print(f"有效分子数: {summary['valid_mols']}")
    print(f"QED 平均值: {summary['QED_mean']}")
    print(f"LogP 平均值: {summary['LogP_mean']}")
    print(f"Lipinski 平均符合数: {summary['Lipinski_mean']}")
    print(f"Diversity: {summary['Diversity']}")
    print(f"单口袋指标表已保存: {pocket_csv}")

# 保存五个口袋合并后的逐分子表
all_df = pd.DataFrame(all_rows)
all_csv = os.path.join(OUT_DIR, "all_guidance_molecules_properties.csv")
all_df.to_csv(all_csv, index=False)

# 保存 summary
summary_df = pd.DataFrame(summary_rows)
summary_csv = os.path.join(OUT_DIR, "guidance_summary_by_pocket.csv")
summary_df.to_csv(summary_csv, index=False)

# 保存 overall diversity
overall_avg_sim, overall_diversity, overall_sims = calc_diversity(all_valid_mols)

if overall_sims:
    sim_csv = os.path.join(OUT_DIR, "guidance_tanimoto_similarities_all.csv")
    pd.Series(overall_sims, name="Tanimoto").to_csv(sim_csv, index=False)
else:
    sim_csv = None

print("\n==============================")
print("五个 guidance 口袋整体结果")
print("==============================")
print(f"总有效分子数: {len(all_df)}")

if len(all_df) > 0:
    print(f"QED 平均值: {all_df['QED'].mean():.4f}  范围: {all_df['QED'].min():.4f} ~ {all_df['QED'].max():.4f}")
    print(f"LogP 平均值: {all_df['LogP'].mean():.4f}  范围: {all_df['LogP'].min():.4f} ~ {all_df['LogP'].max():.4f}")
    if SA_AVAILABLE:
        print(f"SA_Score 平均值: {all_df['SA_Score'].mean():.4f}  范围: {all_df['SA_Score'].min():.4f} ~ {all_df['SA_Score'].max():.4f}")
    print(f"Lipinski 平均符合数: {all_df['Lipinski'].mean():.4f}")
    print(f"Lipinski 通过率 >=4: {(all_df['Lipinski'] >= 4).mean() * 100:.2f}%")
    print(f"整体平均 Tanimoto 相似度: {overall_avg_sim:.4f}")
    print(f"整体 Diversity = 1 - AvgSimilarity: {overall_diversity:.4f}")

    if all_df["VinaScore"].notna().any():
        print(f"VinaScore 平均值: {all_df['VinaScore'].dropna().mean():.4f}")
    else:
        print("VinaScore: 当前 SDF 中未检测到 vina_score/affinity 字段，因此该列为空。")

print("\n保存文件:")
print(f"逐分子总表: {all_csv}")
print(f"分口袋汇总表: {summary_csv}")
if sim_csv:
    print(f"Tanimoto 相似度分布: {sim_csv}")
