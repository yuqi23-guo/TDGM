import pathlib,json
import numpy as np,pandas as pd,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
REF=pathlib.Path('/root/autodl-tmp/tdgm_schedule_confirm_20260917/results');SEL=pathlib.Path('/root/autodl-tmp/tdgm_strength_confirm_20260918/results');OUT=SEL/'summary';ths=np.round(np.arange(1.0,1.81,.1),1);rows=[]
for b in sorted(REF.glob('p*_s*_a*')):
 prot=torch.load(b/'initial_state.pt',map_location='cpu')['kwargs']['protein_pos'].float();pi=int(b.name.split('_')[0][1:])
 for a,p in [('prior_only',b/'prior_only'/'trajectory.pt'),('uniform_peak',b/'uniform_peak'/'trajectory.pt'),('window_50_80_s035',SEL/b.name/'window_50_80_s035'/'trajectory.pt')]:
  lig=torch.load(p,map_location='cpu')['pos'].float();near=torch.cdist(lig,prot).min(1).values.numpy()
  for t in ths:rows.append({'block':b.name,'pocket_index':pi,'arm':a,'threshold':t,'fraction':float((near<t).mean())})
d=pd.DataFrame(rows);d.to_csv(OUT/'penetration_threshold_curve.csv',index=False);diff=[]
for t in ths:
 z=d[d.threshold==t].pivot_table(index=['block','pocket_index'],columns='arm',values='fraction');q=(z.window_50_80_s035-z.uniform_peak).groupby('pocket_index').mean().to_numpy();rng=np.random.default_rng(919+int(t*10));bs=q[rng.integers(0,len(q),size=(20000,len(q)))].mean(1);diff.append({'threshold':t,'mean':q.mean(),'ci_low':np.quantile(bs,.025),'ci_high':np.quantile(bs,.975)})
D=pd.DataFrame(diff);D.to_csv(OUT/'penetration_threshold_difference.csv',index=False);M=d.groupby(['arm','threshold']).fraction.mean().reset_index();fig,ax=plt.subplots(1,2,figsize=(9.5,3.7));colors={'prior_only':'#777','uniform_peak':'#b5443c','window_50_80_s035':'#315c8c'};labels={'prior_only':'Prior','uniform_peak':'Uniform strong','window_50_80_s035':'Window .035'}
for a,g in M.groupby('arm'):ax[0].plot(g.threshold,g.fraction,marker='o',color=colors[a],label=labels[a]);ax[0].set_xlabel('Severe-contact threshold (Å)');ax[0].set_ylabel('Ligand-atom fraction below threshold');ax[0].legend(frameon=False);ax[0].set_title('A  Penetration severity profile')
ax[1].plot(D.threshold,D['mean'],marker='o',color='#315c8c');ax[1].fill_between(D.threshold,D.ci_low,D.ci_high,color='#315c8c',alpha=.2);ax[1].axhline(0,color='black',lw=.8);ax[1].set_xlabel('Distance threshold (Å)');ax[1].set_ylabel('Window − uniform fraction');ax[1].set_title('B  Pocket-bootstrap paired difference')
fig.tight_layout();fig.savefig(OUT/'penetration_threshold_curve.png',dpi=300);fig.savefig(OUT/'penetration_threshold_curve.pdf');print(D.to_string(index=False))
