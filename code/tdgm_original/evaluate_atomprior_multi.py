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

root = "evaluation_guidance_results/atomprior_s1"
rows = []

for sdf in sorted(glob.glob(os.path.join(root, "*", "generate_ref", "*.sdf"))):
    pdbid = sdf.split(os.sep)[2]

    suppl = Chem.SDMolSupplier(sdf, sanitize=True, removeHs=False)
    for mol in suppl:
        if mol is None:
            continue

        atoms = [a.GetSymbol() for a in mol.GetAtoms()]
        n_atoms = len(atoms)
        hetero = sum(1 for x in atoms if x not in ["C", "H"])

        rows.append({
            "group": "guidance_atomprior_s1",
            "pdbid": pdbid,
            "filename": os.path.basename(sdf),
            "smiles": Chem.MolToSmiles(mol),
            "QED": QED.qed(mol),
            "LogP": Descriptors.MolLogP(mol),
            "SA_Score": sascorer.calculateScore(mol) if SA_AVAILABLE else None,
            "MW": Descriptors.MolWt(mol),
            "TPSA": rdMolDescriptors.CalcTPSA(mol),
            "HBA": Lipinski.NumHAcceptors(mol),
            "HBD": Lipinski.NumHDonors(mol),
            "RotBonds": Lipinski.NumRotatableBonds(mol),
            "Lipinski": sum([
                Lipinski.NumHDonors(mol) <= 5,
                Lipinski.NumHAcceptors(mol) <= 10,
                Descriptors.MolWt(mol) <= 500,
                Descriptors.MolLogP(mol) <= 5,
                Lipinski.NumRotatableBonds(mol) <= 10
            ]),
            "HeteroRatio": hetero / n_atoms if n_atoms else None,
            "C": atoms.count("C"),
            "N": atoms.count("N"),
            "O": atoms.count("O"),
            "S": atoms.count("S"),
            "F": atoms.count("F"),
            "P": atoms.count("P"),
            "Cl": atoms.count("Cl"),
            "Br": atoms.count("Br"),
            "QED_ALERTS": QED.properties(mol).ALERTS,
        })

df = pd.DataFrame(rows)
os.makedirs("evaluation_guidance_results", exist_ok=True)

detail_csv = "evaluation_guidance_results/atomprior_s1_all_molecules_diagnosis.csv"
summary_csv = "evaluation_guidance_results/atomprior_s1_summary_by_pocket.csv"

df.to_csv(detail_csv, index=False)

cols = [
    "QED", "LogP", "SA_Score", "Lipinski", "MW", "TPSA", "HBA", "HBD",
    "RotBonds", "HeteroRatio", "C", "N", "O", "S", "F", "P", "Cl", "Br",
    "QED_ALERTS"
]

summary = df.groupby("pdbid")[cols].mean()
summary.loc["ALL_MEAN"] = df[cols].mean()
summary.to_csv(summary_csv)

print("valid molecules:", len(df))
print("\n=== atom-prior summary by pocket ===")
print(summary.to_string())

print("\nSaved:")
print(detail_csv)
print(summary_csv)
