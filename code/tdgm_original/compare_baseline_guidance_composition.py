from rdkit import Chem
from rdkit.Chem import Descriptors, QED, Lipinski, rdMolDescriptors
import os, glob
import pandas as pd
import numpy as np

try:
    from rdkit.Chem import RDConfig
    import sys
    sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
    import sascorer
    SA_AVAILABLE = True
except Exception:
    SA_AVAILABLE = False

# 当前 guidance 目录
GUIDANCE_DIRS = {
    "guidance_2o98": "data/crossdocked_pocket10/1433C_TOBAC_1_256_0/generate_ref",
}

# baseline：扫描所有 generate_ref，但排除你当前/坏的 guidance 目录
EXCLUDE_KEYWORDS = [
    "1433C_TOBAC_1_256_0/generate_ref",
    "MELK_HUMAN_2_336_0/generate_ref",
    "MEN1_HUMAN_1_602_0/generate_ref",
    "MERTK_HUMAN_570_864_0/generate_ref",
    "MET_HUMAN_1048_1351_0/generate_ref",
    "generate_ref_guidance_bad",
]

def mol_features(mol, group, sdf_file):
    atoms = [a.GetSymbol() for a in mol.GetAtoms()]
    n_atoms = len(atoms)
    hetero = sum(1 for x in atoms if x not in ["C", "H"])
    logp = Descriptors.MolLogP(mol)
    hba = Lipinski.NumHAcceptors(mol)
    hbd = Lipinski.NumHDonors(mol)
    rot = Lipinski.NumRotatableBonds(mol)
    mw = Descriptors.MolWt(mol)
    tpsa = rdMolDescriptors.CalcTPSA(mol)
    qed = QED.qed(mol)
    alerts = QED.properties(mol).ALERTS
    sa = sascorer.calculateScore(mol) if SA_AVAILABLE else None

    return {
        "group": group,
        "file": sdf_file,
        "smiles": Chem.MolToSmiles(mol),
        "QED": qed,
        "LogP": logp,
        "SA_Score": sa,
        "MW": mw,
        "TPSA": tpsa,
        "HBA": hba,
        "HBD": hbd,
        "RotBonds": rot,
        "HeteroRatio": hetero / n_atoms if n_atoms else None,
        "C": atoms.count("C"),
        "N": atoms.count("N"),
        "O": atoms.count("O"),
        "S": atoms.count("S"),
        "F": atoms.count("F"),
        "P": atoms.count("P"),
        "Cl": atoms.count("Cl"),
        "Br": atoms.count("Br"),
        "QED_ALERTS": alerts,
    }

rows = []

# baseline
baseline_dirs = []
for d in glob.glob("data/crossdocked_pocket10/*/generate_ref"):
    if any(k in d for k in EXCLUDE_KEYWORDS):
        continue
    baseline_dirs.append(d)

for d in baseline_dirs:
    for sdf in glob.glob(os.path.join(d, "*.sdf")):
        suppl = Chem.SDMolSupplier(sdf, sanitize=True, removeHs=False)
        for mol in suppl:
            if mol is not None:
                rows.append(mol_features(mol, "baseline", sdf))

# guidance
for group, d in GUIDANCE_DIRS.items():
    for sdf in glob.glob(os.path.join(d, "*.sdf")):
        suppl = Chem.SDMolSupplier(sdf, sanitize=True, removeHs=False)
        for mol in suppl:
            if mol is not None:
                rows.append(mol_features(mol, group, sdf))

df = pd.DataFrame(rows)
os.makedirs("evaluation_guidance_results", exist_ok=True)
df.to_csv("evaluation_guidance_results/baseline_vs_guidance_composition_detail.csv", index=False)

summary_cols = [
    "QED", "LogP", "SA_Score", "MW", "TPSA", "HBA", "HBD", "RotBonds",
    "HeteroRatio", "C", "N", "O", "S", "F", "P", "Cl", "Br", "QED_ALERTS"
]

summary = df.groupby("group")[summary_cols].agg(["count", "mean", "min", "max"])
summary.to_csv("evaluation_guidance_results/baseline_vs_guidance_composition_summary.csv")

print("baseline dirs:", len(baseline_dirs))
print("total molecules:", len(df))
print("\n=== summary mean ===")
means = df.groupby("group")[summary_cols].mean()
print(means.to_string())

print("\nSaved:")
print("evaluation_guidance_results/baseline_vs_guidance_composition_detail.csv")
print("evaluation_guidance_results/baseline_vs_guidance_composition_summary.csv")
