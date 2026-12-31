
"""Release-level verification for the TDGM Bioinformatics code/data repository.

Checks the machine-readable tables that can be regenerated from the included
data. Table 1 is reported from the manuscript; the original-protocol candidate
archive is not part of this release, so it is checked for shape only.
"""
from pathlib import Path
import csv, math
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

def read_csv(p):
    return pd.read_csv(ROOT/p)

def close(a,b,tol=1e-6):
    if isinstance(a,str) or isinstance(b,str):
        return str(a)==str(b)
    return abs(float(a)-float(b))<=tol

# --- Table 1 shape only
t1=read_csv("results/table1_main.csv")
assert len(t1)==7 and list(t1.columns)==["Method","Vina","QED","SA","LogP","Lipinski","Diversity","MW"]
print("Table 1: 7 rows present (reported aggregate; see docs/PROVENANCE.md).")

# --- Table 2
cp=read_csv("data/ablation_24groups/common_protocol/common_protocol_2026_summary.csv")
piv=cp.pivot(index="method",columns="metric",values="mean")
mapping=[("Uniform, raw","TDGM-uniform-raw"),("Uniform, projected","TDGM-uniform-projected"),("Late, raw","TDGM-late-raw"),("Late, projected (TDGM)","TDGM")]
reported=read_csv("results/table2_ablation.csv").set_index("Condition")
for label,m in mapping:
    r=piv.loc[m]
    got=reported.loc[label]
    assert int(got["Joint_n"])==int(round(r["joint_feasible_yield"]*432))
    assert close(got["Joint_pct"],round(r["joint_feasible_yield"]*100,2),0.005)
    assert close(got["Steric_pct"],round(r["steric_yield"]*100,2),0.005)
    assert close(got["Valid_pct"],round(r["validity"]*100,2),0.005)
    assert close(got["Bond_MAE_A"],round(r["bond_error"],3),0.0005)
    assert close(got["minPL_A"],round(r["minpl"],3),0.0005)
    assert close(got["Clash25"],round(r["clash25"],3),0.0005)
    assert close(got["QED_aw"],round(r["qed_attempt_weighted"],3),0.0005)
# Independently aggregate the attempt-level records group by group, then average
# over groups. This mirrors the archived common-protocol aggregator.
att = read_csv("data/ablation_24groups/common_protocol/common_protocol_2026_attempts.csv")
gm = (att.groupby(["method", "alias"])
         .agg(valid=("valid", "mean"),
              steric=("steric", "mean"),
              joint=("joint", "mean"),
              qed=("qed", lambda x: x.fillna(0).mean()),
              bond=("bond", lambda x: x.dropna().mean()),
              minpl=("minpl", lambda x: x.dropna().mean()),
              clash=("clash25", lambda x: x.dropna().mean()))
         .reset_index().groupby("method")[["valid", "steric", "joint", "qed", "bond", "minpl", "clash"]].mean())
for label, m in mapping:
    r = piv.loc[m]
    assert close(gm.loc[m, "valid"], r["validity"], 1e-9)
    assert close(gm.loc[m, "steric"], r["steric_yield"], 1e-9)
    assert close(gm.loc[m, "joint"], r["joint_feasible_yield"], 1e-9)
    assert close(gm.loc[m, "qed"], r["qed_attempt_weighted"], 1e-9)
    assert close(gm.loc[m, "bond"], r["bond_error"], 1e-9)
    assert close(gm.loc[m, "minpl"], r["minpl"], 1e-9)
    assert close(gm.loc[m, "clash"], r["clash25"], 1e-9)
print("Table 2: regenerated from common_protocol_2026_summary.csv and attempt-level records.")

# --- S1
eff=read_csv("data/temporal/schedule/clean_profile/efficiency_ratio_bootstrap.csv")
s1=read_csv("results/supp_table_s1.csv")
for _,row in s1.iterrows():
    split_dev="development"; split_conf="confirmation"
    metric="per_path" if row["Normalization"]=="Per unit of path length" else "per_active_step"
    dev=eff[(eff.split==split_dev)&(eff.metric==metric)].iloc[0]
    conf=eff[(eff.split==split_conf)&(eff.metric==metric)].iloc[0]
    assert close(row["Development"],round(dev.point_ratio_window_over_uniform,2),0.005)
    assert close(row["Development_CI_low"],round(dev.ratio_ci_low,2),0.005)
    assert close(row["Development_CI_high"],round(dev.ratio_ci_high,2),0.005)
    assert close(row["Confirmation"],round(conf.point_ratio_window_over_uniform,2),0.005)
    assert close(row["Confirmation_CI_low"],round(conf.ratio_ci_low,2),0.005)
    assert close(row["Confirmation_CI_high"],round(conf.ratio_ci_high,2),0.005)
print("Table S1: regenerated from efficiency_ratio_bootstrap.csv.")

# --- S2
prof=read_csv("data/temporal/schedule/clean_profile/clean_profile_summary.csv")
s2=read_csv("results/supp_table_s2.csv")
amap={"Prior only":"prior_only","Uniform, matched budget":"uniform_budget30","Uniform, strong":"uniform_peak","Window":"window_50_80"}
for _,row in s2.iterrows():
    r=prof[prof.arm==amap[row["Guidance"]]].iloc[0]
    assert close(row["Mean_s"],round(r.mean_seconds,4),0.00005)
    assert close(row["Median_s"],round(r.median_seconds,4),0.00005)
    assert close(row["Q1_s"],round(r.q25_seconds,4),0.00005)
    assert close(row["Q3_s"],round(r.q75_seconds,4),0.00005)
print("Table S2: regenerated from clean_profile_summary.csv.")

# --- S3
arm=read_csv("data/temporal/schedule/strength_summary/arm_summary.csv")
pair=read_csv("data/temporal/schedule/strength_summary/paired_cluster_bootstrap.csv")
strong=arm[arm.arm=="uniform_peak"].iloc[0]; window=arm[arm.arm=="window_50_80_s035"].iloc[0]
s3=read_csv("results/supp_table_s3.csv").set_index("Metric")
def pg(metric):
    return pair[(pair.contrast=="window_50_80_s035_vs_uniform_peak")&(pair.metric==metric)].iloc[0]
checks=[
 ("Clash energy (1e-5)",strong.clash_energy*1e5,window.clash_energy*1e5,pg("raw_pl_clash_energy")["mean"]*1e5),
 ("Connected fraction",strong.connected_rate,window.connected_rate,pg("connected_num")["mean"]),
 ("Reconstructed fraction",strong.reconstruction_rate,window.reconstruction_rate,pg("reconstruction_num")["mean"]),
 ("Correction path length",strong.actual_path,window.actual_path,pg("actual_path_length")["mean"]),
 ("Internal pair RMSD (A)",strong.internal_pair_rmsd_vs_prior,window.internal_pair_rmsd_vs_prior,pg("internal_pair_rmsd_vs_prior")["mean"]),
]
for name,a,b,c in checks:
    row=s3.loc[name]
    assert close(row["Strong_uniform"],a,0.01 if name=="Clash energy (1e-5)" else 0.0002)
    assert close(row["Window_0.035"],b,0.01 if name=="Clash energy (1e-5)" else 0.0002)
    assert close(row["Difference"],c,0.01 if name=="Clash energy (1e-5)" else 0.0002)
print("Table S3: regenerated from strength-confirmation summaries.")

# --- S4
phys=read_csv("data/geometry_100pocket/summary/physics_metrics_all_1000.csv")
def read_ids(path):
    out=set()
    for line in open(ROOT/path):
        line=line.strip()
        if line:
            p=line.split("/"); out.add((p[0],p[1].replace("_stdout.txt","")))
    return out
def subset(model,ids):
    return phys[(phys.method==model)&phys.apply(lambda r:(r.pocket,r.ligand) in ids,axis=1)].copy()
pmdm=subset("pmdm_guidance0",read_ids("data/geometry_100pocket/retained_ids/pmdm_985_vina_ids.txt"))
tdgm=subset("hybrid_bindgeom_v1",read_ids("data/geometry_100pocket/retained_ids/tdgm_964_vina_ids.txt"))
assert len(pmdm)==985 and len(tdgm)==964
s4=read_csv("results/supp_table_s4.csv").set_index("Metric")
def s4vals(df):
    x=(df.MMFF_strain_per_heavy>100).astype(float)
    return {
      "Bond MSE (A^2)":(df.bond_mse.mean(),df.groupby("pocket").bond_mse.mean().mean()),
      "Ligand clash rate":(df.ligand_clash_rate.mean(),df.groupby("pocket").ligand_clash_rate.mean().mean()),
      "PL clash rate (1e-4)":(df.clash_rate.mean()*1e4,df.groupby("pocket").clash_rate.mean().mean()*1e4),
      "Min PL distance (A)":(df.min_pl_dist.mean(),df.groupby("pocket").min_pl_dist.mean().mean()),
      "Fraction with MMFF > 100":(x.mean(),x.groupby(df.pocket).mean().mean()),
    }
vp=s4vals(pmdm); vt=s4vals(tdgm)
for name in ["Bond MSE (A^2)","Ligand clash rate","PL clash rate (1e-4)","Min PL distance (A)","Fraction with MMFF > 100"]:
    row=s4.loc[name]
    assert close(row["PMDM_by_molecule"],vp[name][0],0.0006)
    assert close(row["TDGM_by_molecule"],vt[name][0],0.0006)
    assert close(row["PMDM_by_pocket"],vp[name][1],0.0006)
    assert close(row["TDGM_by_pocket"],vt[name][1],0.0006)
print("Table S4: regenerated from the retained 985 PMDM + 964 TDGM sets.")

# --- S5 contact counts
s5=read_csv("results/supp_table_s5.csv")
folders={"A":"c0096_3vrj_c009_3","B":"c0091_3vri_c009_9","C":"c0095_3vrj_c009_1","D":"c0093_3vrj_c009_9"}
for _,row in s5.iterrows():
    d=ROOT/"data/cases/docking_cases"/folders[row["Panel"]]
    inter=pd.read_csv(d/(folders[row["Panel"]]+"_interactions.csv"))
    assert len(inter)==int(row["Contacts"])
    assert int((inter["type"]=="H-bond/proximal polar").sum())==int(row["H_bonds"])
print("Table S5: contact and hydrogen-bond counts match the case interaction files.")

# --- structural counts
n_sdf_p=len(list((ROOT/"data/structures/pmdm_985").rglob("*.sdf")))
n_sdf_t=len(list((ROOT/"data/structures/tdgm_964").rglob("*.sdf")))
assert n_sdf_p==985 and n_sdf_t==964
n_pockets=len(list((ROOT/"data/pockets/pmdm_valid100/crossdocked_pocket10").glob("*/*_pocket10.pdb")))
assert n_pockets==100
mr=read_csv("data/ablation_24groups/summary/matched_requests.csv")
att=read_csv("data/ablation_24groups/common_protocol/common_protocol_2026_attempts.csv")
assert len(mr)==1728
assert len(att)==7*432
print(f"Structural checks: {n_pockets} pockets, {n_sdf_p} PMDM + {n_sdf_t} TDGM retained structures, {len(mr)} matched requests, {len(att)} common-protocol attempts.")
print("ALL RELEASE CHECKS PASSED")


