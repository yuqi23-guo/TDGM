import argparse,json,pathlib,re
import numpy as np,pandas as pd,torch
from rdkit import Chem

def cluster_eff(d,arm,scheduled,reps=20000,seed=8841):
    z=d[d.arm.isin(["prior_only",arm])].pivot_table(index=["block","pocket_index"],columns="arm",values=["raw_pl_clash_energy","actual_path_length","nonzero_correction_updates"],aggfunc="first")
    x=pd.DataFrame({
      "pocket_index":z.index.get_level_values("pocket_index").to_numpy(),
      "benefit":(z[("raw_pl_clash_energy","prior_only")]-z[("raw_pl_clash_energy",arm)]).to_numpy(),
      "path":z[("actual_path_length",arm)].to_numpy(),
      "active":z[("nonzero_correction_updates",arm)].to_numpy(),
    }).groupby("pocket_index",as_index=True).mean()
    rng=np.random.default_rng(seed);n=len(x);ids=rng.integers(0,n,size=(reps,n))
    benefit=x.benefit.to_numpy()[ids].mean(1);path=x.path.to_numpy()[ids].mean(1);active=x.active.to_numpy()[ids].mean(1)
    return {
      "arm":arm,"pockets":n,"scheduled_steps":scheduled,
      "mean_benefit":float(x.benefit.mean()),"mean_path":float(x.path.mean()),"mean_active":float(x.active.mean()),
      "eff_per_path":float(x.benefit.mean()/x.path.mean()),
      "eff_per_scheduled_step":float(x.benefit.mean()/scheduled),
      "eff_per_active_step":float(x.benefit.mean()/x.active.mean()),
      "_boot_path":benefit/path,"_boot_sched":benefit/scheduled,"_boot_active":benefit/active,
    }

def load_rows(base):
 rows=[]
 for f in pathlib.Path(base,"results").glob("p*_s*_a*/*/result.json"):
  r=json.load(open(f));r["block"]=f.parent.parent.name;rows.append(r)
 d=pd.DataFrame(rows)
 for c in ["pocket_index","raw_pl_clash_energy","raw_pl_clash_atom_fraction","actual_path_length","nonzero_correction_updates","mmff94_raw_energy","heavy_atoms"]:
  if c in d:d[c]=pd.to_numeric(d[c],errors="coerce")
 return d

def spatial_and_geometry(base,d):
 base=pathlib.Path(base);out=[]
 pt=Chem.GetPeriodicTable()
 for block,g in d.groupby("block"):
  st=torch.load(base/"results"/block/"initial_state.pt",map_location="cpu")
  prot=st["kwargs"]["protein_pos"].float()
  pcom=prot.mean(0);pmin=prot.min(0).values;pmax=prot.max(0).values
  for _,r in g.iterrows():
   arm=r.arm;tr=torch.load(base/"results"/block/arm/"trajectory.pt",map_location="cpu")
   lig=tr["pos"].float();dist=torch.cdist(lig,prot);near=dist.min(1).values
   rec={
    "block":block,"pocket_index":int(r.pocket_index),"arm":arm,
    "ligand_com_to_pocket_com":float((lig.mean(0)-pcom).norm()),
    "contact_pairs_4A":int((dist<4).sum()),"contact_pairs_6A":int((dist<6).sum()),
    "ligand_contact_fraction_4A":float((near<4).float().mean()),
    "ligand_contact_fraction_6A":float((near<6).float().mean()),
    "bbox_fraction_margin0":float(((lig>=pmin)&(lig<=pmax)).all(1).float().mean()),
    "bbox_fraction_margin2":float(((lig>=pmin-2)&(lig<=pmax+2)).all(1).float().mean()),
   }
   sdf=base/"results"/block/arm/"molecule.sdf"
   ratios=[]
   if sdf.exists():
    mol=next((m for m in Chem.SDMolSupplier(str(sdf),removeHs=False,sanitize=False) if m is not None),None)
    if mol is not None and mol.GetNumConformers():
     conf=mol.GetConformer()
     for bond in mol.GetBonds():
      i,j=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()
      pi=np.array(conf.GetAtomPosition(i));pj=np.array(conf.GetAtomPosition(j))
      expected=pt.GetRcovalent(mol.GetAtomWithIdx(i).GetAtomicNum())+pt.GetRcovalent(mol.GetAtomWithIdx(j).GetAtomicNum())
      if expected>0:ratios.append(float(np.linalg.norm(pi-pj)/expected))
   rec["bond_ratio_n"]=len(ratios)
   rec["bond_ratio_outlier_fraction"]=float(np.mean([(x<.75 or x>1.35) for x in ratios])) if ratios else np.nan
   rec["bond_ratio_log_abs_mean"]=float(np.mean(np.abs(np.log(np.clip(ratios,1e-6,None))))) if ratios else np.nan
   rec["mmff_energy_per_heavy_atom"]=float(r.mmff94_raw_energy/r.heavy_atoms) if pd.notna(r.get("mmff94_raw_energy")) and pd.notna(r.get("heavy_atoms")) and r.heavy_atoms>0 else np.nan
   out.append(rec)
 return pd.DataFrame(out)

def cluster_pair(d,a,b,metric,reps=10000,seed=3317):
 w=d.pivot_table(index=["block","pocket_index"],columns="arm",values=metric,aggfunc="first")
 z=(w[a]-w[b]).rename("delta").reset_index().dropna()
 q=z.groupby("pocket_index").delta.mean().to_numpy()
 if len(q)==0:return {"mean":None,"ci_low":None,"ci_high":None,"pockets":0}
 rng=np.random.default_rng(seed);bs=q[rng.integers(0,len(q),size=(reps,len(q)))].mean(1)
 return {"mean":float(q.mean()),"ci_low":float(np.quantile(bs,.025)),"ci_high":float(np.quantile(bs,.975)),"pockets":len(q)}

def main():
 ap=argparse.ArgumentParser();ap.add_argument("--base",required=True);ap.add_argument("--window",default="window_50_80");ap.add_argument("--uniform",default="uniform_budget30");args=ap.parse_args()
 base=pathlib.Path(args.base);out=base/"results"/"summary";out.mkdir(exist_ok=True)
 d=load_rows(base);sg=spatial_and_geometry(base,d);sg.to_csv(out/"spatial_geometry_metrics.csv",index=False)
 sched={args.uniform:100,args.window:30}
 eu=cluster_eff(d,args.uniform,sched[args.uniform]);ew=cluster_eff(d,args.window,sched[args.window])
 rng_summary={}
 for name,key in [("per_path","_boot_path"),("per_scheduled_step","_boot_sched"),("per_active_step","_boot_active")]:
  ratio=ew[key]/eu[key];diff=ew[key]-eu[key]
  valid=np.isfinite(ratio)&(eu[key]>0)&(ew[key]>0)
  ratio_valid=ratio[valid]
  point_key={"_boot_path":"eff_per_path","_boot_sched":"eff_per_scheduled_step","_boot_active":"eff_per_active_step"}[key]
  rng_summary[name]={
   "uniform_point":float(eu[point_key]),"window_point":float(ew[point_key]),
   "point_ratio_window_over_uniform":float(ew[point_key]/eu[point_key]),
   "bootstrap_valid_fraction":float(valid.mean()),
   "bootstrap_median_ratio":float(np.median(ratio_valid)),
   "ratio_ci_low":float(np.quantile(ratio_valid,.025)),"ratio_ci_high":float(np.quantile(ratio_valid,.975)),
   "difference":float(np.mean(diff)),"difference_ci_low":float(np.quantile(diff,.025)),"difference_ci_high":float(np.quantile(diff,.975)),
  }
 for x in [eu,ew]:
  for k in list(x):
   if k.startswith("_"):x.pop(k)
 metrics=["ligand_com_to_pocket_com","contact_pairs_4A","contact_pairs_6A","ligand_contact_fraction_4A","ligand_contact_fraction_6A","bbox_fraction_margin0","bbox_fraction_margin2","bond_ratio_outlier_fraction","bond_ratio_log_abs_mean","mmff_energy_per_heavy_atom"]
 contrasts=[]
 for metric in metrics:
  contrasts.append({"contrast":f"{args.window}_vs_{args.uniform}","metric":metric,**cluster_pair(sg,args.window,args.uniform,metric)})
  contrasts.append({"contrast":f"{args.uniform}_vs_prior","metric":metric,**cluster_pair(sg,args.uniform,"prior_only",metric)})
  contrasts.append({"contrast":f"{args.window}_vs_prior","metric":metric,**cluster_pair(sg,args.window,"prior_only",metric)})
 pd.DataFrame(contrasts).to_csv(out/"spatial_geometry_cluster_bootstrap.csv",index=False)
 report={"base":str(base),"rows":len(d),"efficiency":{"uniform":eu,"window":ew,"bootstrap_comparison":rng_summary},"spatial_geometry_contrasts":contrasts}
 (out/"efficiency_contact_summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
 print(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":main()
