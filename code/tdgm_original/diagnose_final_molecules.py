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

folder = sys.argv[1] if len(sys.argv) > 1 else "data/crossdocked_pocket10/1433C_TOBAC_1_256_0/generate_ref"
out_csv = sys.argv[2] if len(sys.argv) > 2 else "evaluation_guidance_results/2o98_final_molecule_diagnosis.csv"
os.makedirs("evaluation_guidance_results", exist_ok=True)

rows = []

for sdf in sorted(glob.glob(os.path.join(folder, "*.sdf"))):
    suppl = Chem.SDMolSupplier(sdf, sanitize=True, removeHs=False)
    for mol in suppl:
        if mol is None:
            continue

        smiles = Chem.MolToSmiles(mol)
        qed_val = QED.qed(mol)
        qed_props = QED.properties(mol)

        atoms = [a.GetSymbol() for a in mol.GetAtoms()]
        n_atoms = len(atoms)
        n_c = atoms.count("C")
        n_n = atoms.count("N")
        n_o = atoms.count("O")
        n_s = atoms.count("S")
        n_f = atoms.count("F")
        n_p = atoms.count("P")
        n_cl = atoms.count("Cl")
        n_br = atoms.count("Br")
        n_hetero = sum(1 for x in atoms if x not in ["C", "H"])

        logp = Descriptors.MolLogP(mol)
        sa = sascorer.calculateScore(mol) if SA_AVAILABLE else None
        mw = Descriptors.MolWt(mol)
        tpsa = rdMolDescriptors.CalcTPSA(mol)
        hba = Lipinski.NumHAcceptors(mol)
        hbd = Lipinski.NumHDonors(mol)
        rot = Lipinski.NumRotatableBonds(mol)
        rings = rdMolDescriptors.CalcNumRings(mol)
        arom_rings = rdMolDescriptors.CalcNumAromaticRings(mol)

        lipinski = sum([
            hbd <= 5,
            hba <= 10,
            mw <= 500,
            logp <= 5,
            rot <= 10
        ])

        rows.append({
            "filename": os.path.basename(sdf),
            "smiles": smiles,
            "QED": qed_val,
            "LogP": logp,
            "SA_Score": sa,
            "MW": mw,
            "TPSA": tpsa,
            "HBA": hba,
            "HBD": hbd,
            "RotBonds": rot,
            "Lipinski": lipinski,
            "RingCount": rings,
            "AromaticRings": arom_rings,
            "Atoms": n_atoms,
            "C": n_c,
            "N": n_n,
            "O": n_o,
            "S": n_s,
            "F": n_f,
            "P": n_p,
            "Cl": n_cl,
            "Br": n_br,
            "HeteroAtoms": n_hetero,
            "HeteroRatio": n_hetero / n_atoms if n_atoms else None,
            "QED_MW": qed_props.MW,
            "QED_ALOGP": qed_props.ALOGP,
            "QED_HBA": qed_props.HBA,
            "QED_HBD": qed_props.HBD,
            "QED_PSA": qed_props.PSA,
            "QED_ROTB": qed_props.ROTB,
            "QED_AROM": qed_props.AROM,
            "QED_ALERTS": qed_props.ALERTS,
        })

df = pd.DataFrame(rows)
df.to_csv(out_csv, index=False)

print(f"valid molecules: {len(df)}")
print(f"saved: {out_csv}")

if len(df) > 0:
    print("\n=== 指标均值 ===")
    for col in ["QED", "LogP", "SA_Score", "MW", "TPSA", "HBA", "HBD", "RotBonds", "Lipinski", "HeteroRatio", "N", "O", "S", "F", "P", "QED_ALERTS"]:
        if col in df.columns:
            print(f"{col}: mean={df[col].mean():.4f}, min={df[col].min():.4f}, max={df[col].max():.4f}")

    print("\n=== 与 QED 的相关性，负值越大说明越可能拉低 QED ===")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    corr = df[numeric_cols].corr(numeric_only=True)["QED"].sort_values()
    print(corr.to_string())

    print("\n=== QED 最低的分子 ===")
    show_cols = ["filename", "QED", "LogP", "SA_Score", "TPSA", "HBA", "HBD", "RotBonds", "HeteroRatio", "N", "O", "S", "F", "P", "QED_ALERTS", "smiles"]
    print(df.sort_values("QED")[show_cols].head(10).to_string(index=False))

    print("\n=== SA 最高的分子 ===")
    print(df.sort_values("SA_Score", ascending=False)[show_cols].head(10).to_string(index=False))
