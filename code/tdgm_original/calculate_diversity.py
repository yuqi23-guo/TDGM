from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
import os
import glob
import pandas as pd
import numpy as np

def calculate_diversity(root_dir="data/crossdocked_pocket10"):
    mols = []
    for pocket_dir in glob.glob(os.path.join(root_dir, "*/generate_ref")):
        sdf_files = glob.glob(os.path.join(pocket_dir, "*.sdf"))
        for sdf_file in sdf_files:
            suppl = Chem.SDMolSupplier(sdf_file)
            for mol in suppl:
                if mol is not None:
                    mols.append(mol)
    
    if len(mols) < 2:
        print("分子数量不足，无法计算多样性")
        return
    
    # 计算 ECFP4 指纹
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in mols]
    
    # 计算平均 Tanimoto 相似度（越低多样性越高）
    similarities = []
    for i in range(len(fps)):
        for j in range(i+1, len(fps)):
            sim = DataStructs.TanimotoSimilarity(fps[i], fps[j])
            similarities.append(sim)
    
    avg_similarity = np.mean(similarities)
    diversity_score = 1 - avg_similarity  # 常用多样性得分
    
    print(f"总分子数量：{len(mols)} 个")
    print(f"**平均 Tanimoto 相似度**：{avg_similarity:.4f}（越低表示多样性越高）")
    print(f"**多样性得分**（1 - 相似度）：{diversity_score:.4f}")
    
    # 保存指纹相似度分布（可选）
    pd.Series(similarities).to_csv("tanimoto_similarities.csv", index=False)

if __name__ == "__main__":
    calculate_diversity()
