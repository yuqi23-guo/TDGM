from rdkit import Chem
from rdkit.Chem import Descriptors, QED, Lipinski
import os
import glob
import pandas as pd
import sys

# SA Score 支持
try:
    from rdkit.Chem import RDConfig
    import sys as python_sys
    python_sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
    import sascorer
    SA_AVAILABLE = True
except:
    SA_AVAILABLE = False
    print("⚠️ SA Score 模块未找到，将跳过 SA 计算")

def calculate_all_properties(root_dir="data/crossdocked_pocket10", output_dir="./results"):
    all_data = []
    
    # 对每个口袋进行评估
    for pocket_dir in glob.glob(os.path.join(root_dir, "*/generate_ref")):
        sdf_files = glob.glob(os.path.join(pocket_dir, "*.sdf"))
        pocket_name = os.path.basename(os.path.dirname(pocket_dir))
        
        for sdf_file in sdf_files:
            try:
                suppl = Chem.SDMolSupplier(sdf_file)
                for mol in suppl:
                    if mol is None:
                        continue
                    
                    qed = QED.qed(mol)
                    logp = Descriptors.MolLogP(mol)
                    sa_score = sascorer.calculateScore(mol) if SA_AVAILABLE else None
                    
                    # Lipinski 规则符合数 (0-5)
                    lipinski_count = sum([
                        Lipinski.NumHDonors(mol) <= 5,
                        Lipinski.NumHAcceptors(mol) <= 10,
                        Descriptors.MolWt(mol) <= 500,
                        logp <= 5,
                        Lipinski.NumRotatableBonds(mol) <= 10
                    ])
                    
                    all_data.append({
                        'pocket': pocket_name,
                        'filename': os.path.basename(sdf_file),
                        'QED': round(qed, 3),
                        'LogP': round(logp, 2),
                        'SA_Score': round(sa_score, 2) if sa_score is not None else None,
                        'Lipinski': lipinski_count,
                        'MW': round(Descriptors.MolWt(mol), 2),
                        'HBA': Lipinski.NumHAcceptors(mol),
                        'HBD': Lipinski.NumHDonors(mol),
                        'RotBonds': Lipinski.NumRotatableBonds(mol)
                    })
            except Exception:
                pass  # 跳过无效分子
    
    if not all_data:
        print("未找到任何有效分子")
        return
    
    df = pd.DataFrame(all_data)
    total_mols = len(df)
    
    print(f"总共处理有效分子数量：{total_mols} 个\n")
    
    print("=== 所有分子的整体平均指标 ===")
    print(f"**QED**：平均值 = {df['QED'].mean():.3f}  (范围 {df['QED'].min():.3f} ~ {df['QED'].max():.3f})")
    print(f"**LogP**：平均值 = {df['LogP'].mean():.2f}  (范围 {df['LogP'].min():.2f} ~ {df['LogP'].max():.2f})")
    if SA_AVAILABLE:
        print(f"**SA_Score**：平均值 = {df['SA_Score'].mean():.2f}  (范围 {df['SA_Score'].min():.2f} ~ {df['SA_Score'].max():.2f})")
    print(f"**Lipinski**：平均符合数 = {df['Lipinski'].mean():.2f}  (范围 {df['Lipinski'].min()} ~ {df['Lipinski'].max()})")
    
    # 保存为每个口袋单独的文件
    output_file = os.path.join(output_dir, f"molecule_properties_{pocket_name}.csv")
    df.to_csv(output_file, index=False)
    print(f"\n💾 保存至：{output_file}")
    
    # 简单统计 Lipinski 通过率 (≥4 为较好)
    lipinski_good = (df['Lipinski'] >= 4).mean() * 100
    print(f"Lipinski 规则通过率 (≥4)：{lipinski_good:.1f}%")

if __name__ == "__main__":
    # 设置你生成结果的根目录
    root_dir = './results'
    output_dir = './evaluation_results'
    
    # 创建保存文件夹
    os.makedirs(output_dir, exist_ok=True)

    calculate_all_properties(root_dir, output_dir)