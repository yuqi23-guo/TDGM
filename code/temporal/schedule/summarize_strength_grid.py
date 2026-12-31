import json,pathlib
from itertools import combinations
import numpy as np,pandas as pd,torch
from rdkit import Chem,DataStructs
from rdkit.Chem import AllChem
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=pathlib.Path(__file__).resolve().parent;ROOT=BASE/'results';OUT=ROOT/'summary';OUT.mkdir(exist_ok=True)
ARMS=['prior_only','uniform_peak','window_50_80_s020','window_50_80_s025','window_50_80_s030','window_50_80_s035']
WINDOWS=ARMS[2:]

def load():
 rows=[]
 for f in sorted(ROOT.glob('p*_s*_a*/*/result.json')):
  r=json.load(open(f));r['block']=f.parent.parent.name;rows.append(r)
 d=pd.DataFrame(rows)
 for c in ['pocket_index','raw_pl_clash_atom_fraction','raw_pl_min_distance','raw_pl_clash_energy','qed','sa_raw','actual_path_length','nonzero_correction_updates']:
  if c in d:d[c]=pd.to_numeric(d[c],errors='coerce')
 return d

def add_geometry(d):
 out=[]
 for block,g in d.groupby('block'):
  bp=torch.load(ROOT/block/'prior_only'/'trajectory.pt',map_location='cpu')['pos'].float();bd=torch.cdist(bp,bp);mask=torch.triu(torch.ones_like(bd,dtype=torch.bool),diagonal=1)
  for _,r in g.iterrows():
   p=torch.load(ROOT/block/r.arm/'trajectory.pt',map_location='cpu')['pos'].float();dd=torch.cdist(p,p)
   out.append({'block':block,'arm':r.arm,'internal_pair_rmsd_vs_prior':float((dd[mask]-bd[mask]).square().mean().sqrt())})
 return d.merge(pd.DataFrame(out),on=['block','arm'],how='left')

def cluster(values,reps=20000,seed=2918):
 q=np.asarray(values,float);q=q[np.isfinite(q)];rng=np.random.default_rng(seed);bs=q[rng.integers(0,len(q),size=(reps,len(q)))].mean(1)
 return {'mean':float(q.mean()),'ci_low':float(np.quantile(bs,.025)),'ci_high':float(np.quantile(bs,.975)),'pockets':len(q)}

def paired(d,a,b,metric):
 w=d.pivot_table(index=['block','pocket_index'],columns='arm',values=metric,aggfunc='first');z=(w[a]-w[b]).rename('delta').reset_index();return cluster(z.groupby('pocket_index').delta.mean().values)

def main():
 d=load();expected=120*len(ARMS)
 if len(d)!=expected or set(d.arm)!=set(ARMS):raise RuntimeError({'expected':expected,'got':len(d),'arms':sorted(set(d.arm))})
 d['connected_num']=d.connected.astype(bool).astype(float);d['reconstruction_num']=d.reconstruction_ok.astype(bool).astype(float);d=add_geometry(d);d.to_csv(OUT/'all_final_rows.csv',index=False)
 summary=d.groupby('arm').agg(n=('block','size'),pockets=('pocket_index','nunique'),reconstruction_rate=('reconstruction_num','mean'),connected_rate=('connected_num','mean'),clash_atom_fraction=('raw_pl_clash_atom_fraction','mean'),clash_energy=('raw_pl_clash_energy','mean'),min_distance=('raw_pl_min_distance','mean'),qed_connected=('qed','mean'),sa_connected=('sa_raw','mean'),actual_path=('actual_path_length','mean'),active_updates=('nonzero_correction_updates','mean'),internal_pair_rmsd_vs_prior=('internal_pair_rmsd_vs_prior','mean')).reindex(ARMS).reset_index();summary.to_csv(OUT/'arm_summary.csv',index=False)
 metrics=['raw_pl_clash_atom_fraction','raw_pl_clash_energy','connected_num','reconstruction_num','qed','sa_raw','actual_path_length','internal_pair_rmsd_vs_prior']
 rows=[]
 for a in WINDOWS:
  for b in ['uniform_peak','prior_only']:
   for m in metrics:rows.append({'contrast':f'{a}_vs_{b}','arm_a':a,'arm_b':b,'metric':m,**paired(d,a,b,m)})
 C=pd.DataFrame(rows);C.to_csv(OUT/'paired_cluster_bootstrap.csv',index=False)
 u=summary.set_index('arm').loc['uniform_peak'];cand=summary[summary.arm.isin(WINDOWS)].copy();cand['path_ratio_vs_uniform_peak']=cand.actual_path/u.actual_path;cand['path_match']=cand.path_ratio_vs_uniform_peak.between(.9,1.1);cand['connectivity_gate']=cand.connected_rate>=u.connected_rate-.02;cand['reconstruction_gate']=cand.reconstruction_rate>=u.reconstruction_rate-.02;cand['all_gates']=cand.path_match&cand.connectivity_gate&cand.reconstruction_gate
 eligible=cand[cand.all_gates].sort_values('clash_energy');selected=None if eligible.empty else eligible.iloc[0].arm
 cand.to_csv(OUT/'selection_table.csv',index=False)
 # Plot endpoint tradeoffs; each point is an arm mean over paired states.
 fig,ax=plt.subplots(2,2,figsize=(10.5,8));colors=['#777','#b5443c','#4c78a8','#3b82b8','#2a8c75','#7a5aa6'];labels=['prior','uniform .01','win .020','win .025','win .030','win .035']
 for a,y,ylabel in [(ax[0,0],'clash_energy','clash energy'),(ax[0,1],'clash_atom_fraction','clash atom fraction'),(ax[1,0],'connected_rate','connected rate'),(ax[1,1],'internal_pair_rmsd_vs_prior','internal pair RMSD vs prior')]:
  a.scatter(summary.actual_path,summary[y],c=colors,s=55)
  for _,r in summary.iterrows():a.annotate(labels[ARMS.index(r.arm)],(r.actual_path,r[y]),fontsize=8,xytext=(3,3),textcoords='offset points')
  a.axvline(u.actual_path*.9,color='#999',ls='--',lw=.8);a.axvline(u.actual_path*1.1,color='#999',ls='--',lw=.8);a.set_xlabel('realized correction path');a.set_ylabel(ylabel)
 fig.suptitle('Window-strength development: realized-action matching');fig.tight_layout();fig.savefig(OUT/'strength_grid_tradeoff.png',dpi=240);fig.savefig(OUT/'strength_grid_tradeoff.pdf')
 report={'complete_rows':len(d),'selection_rule':'path within +/-10% of uniform_peak; connected and reconstruction rates no more than 2 percentage points lower; among eligible choose lowest clash energy','selected':selected,'uniform_peak':u.to_dict(),'candidates':cand.to_dict('records'),'paired_cluster_bootstrap':rows,'boundary':['development selection only','raw generated coordinates','no docking or minimization','point gates require independent confirmation']}
 (OUT/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps({'selected':selected,'candidates':report['candidates']},indent=2))
if __name__=='__main__':main()
