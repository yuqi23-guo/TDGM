import pathlib,json
import numpy as np,pandas as pd,torch
REF=pathlib.Path('/root/autodl-tmp/tdgm_schedule_confirm_20260917/results');SEL=pathlib.Path('/root/autodl-tmp/tdgm_strength_confirm_20260918/results');OUT=SEL/'summary';rows=[]
for b in sorted(REF.glob('p*_s*_a*')):
 prot=torch.load(b/'initial_state.pt',map_location='cpu')['kwargs']['protein_pos'].float();pi=int(b.name.split('_')[0][1:])
 for a,p in [('prior_only',b/'prior_only'/'trajectory.pt'),('uniform_peak',b/'uniform_peak'/'trajectory.pt'),('window_50_80_s035',SEL/b.name/'window_50_80_s035'/'trajectory.pt')]:
  lig=torch.load(p,map_location='cpu')['pos'].float();near=torch.cdist(lig,prot).min(1).values;pen=torch.relu(1.8-near)
  r={'block':b.name,'pocket_index':pi,'arm':a,'mean_nearest_distance':float(near.mean()),'max_penetration':float(pen.max()),'mean_positive_penetration':float(pen[pen>0].mean()) if (pen>0).any() else 0.,'penetration_sq_per_atom':float(pen.square().mean())}
  for t in [1.2,1.4,1.6,1.8]:r[f'fraction_below_{t:.1f}A']=float((near<t).float().mean())
  rows.append(r)
d=pd.DataFrame(rows);d.to_csv(OUT/'penetration_metrics.csv',index=False)
def pair(a,b,m,reps=20000):
 w=d.pivot_table(index=['block','pocket_index'],columns='arm',values=m,aggfunc='first');q=(w[a]-w[b]).groupby('pocket_index').mean().dropna().to_numpy();rng=np.random.default_rng(726);bs=q[rng.integers(0,len(q),size=(reps,len(q)))].mean(1);return {'contrast':f'{a}_vs_{b}','metric':m,'mean':float(q.mean()),'ci_low':float(np.quantile(bs,.025)),'ci_high':float(np.quantile(bs,.975)),'pockets':len(q)}
metrics=[c for c in d.columns if c not in ['block','pocket_index','arm']];out=[]
for m in metrics:
 out.append(pair('window_50_80_s035','uniform_peak',m));out.append(pair('window_50_80_s035','prior_only',m))
pd.DataFrame(out).to_csv(OUT/'penetration_cluster_bootstrap.csv',index=False)
report={'means':d.groupby('arm')[metrics].mean().reset_index().to_dict('records'),'contrasts':out};(OUT/'penetration_summary.json').write_text(json.dumps(report,indent=2));print(pd.DataFrame(report['means']).to_string(index=False));print(pd.DataFrame(out)[lambda x:(x.contrast.str.contains('uniform_peak'))].to_string(index=False))
