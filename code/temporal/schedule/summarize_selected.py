import pathlib,json
import numpy as np,pandas as pd,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
REF=pathlib.Path('/root/autodl-tmp/tdgm_schedule_confirm_20260917/results');BASE=pathlib.Path('/root/autodl-tmp/tdgm_strength_confirm_20260918');ROOT=BASE/'results';OUT=ROOT/'summary';OUT.mkdir(exist_ok=True)
ARMS=['prior_only','uniform_peak','window_50_80_s035'];rows=[];geom=[]
for b in sorted(REF.glob('p*_s*_a*')):
 st=torch.load(b/'initial_state.pt',map_location='cpu');prot=st['kwargs']['protein_pos'].float();pcom=prot.mean(0)
 src={'prior_only':b/'prior_only','uniform_peak':b/'uniform_peak','window_50_80_s035':ROOT/b.name/'window_50_80_s035'}
 bp=torch.load(src['prior_only']/'trajectory.pt',map_location='cpu')['pos'].float();bd=torch.cdist(bp,bp);mask=torch.triu(torch.ones_like(bd,dtype=torch.bool),diagonal=1)
 for a in ARMS:
  x=json.load(open(src[a]/'result.json'));x['block']=b.name;rows.append(x);p=torch.load(src[a]/'trajectory.pt',map_location='cpu')['pos'].float();dd=torch.cdist(p,p);dist=torch.cdist(p,prot);near=dist.min(1).values
  geom.append({'block':b.name,'arm':a,'internal_pair_rmsd_vs_prior':float((dd[mask]-bd[mask]).square().mean().sqrt()),'ligand_com_to_pocket_com':float((p.mean(0)-pcom).norm()),'contact_pairs_4A':int((dist<4).sum()),'contact_pairs_6A':int((dist<6).sum()),'ligand_contact_fraction_4A':float((near<4).float().mean())})
d=pd.DataFrame(rows).merge(pd.DataFrame(geom),on=['block','arm']);d['connected_num']=d.connected.astype(float);d['reconstruction_num']=d.reconstruction_ok.astype(float);d.to_csv(OUT/'all_final_rows.csv',index=False)
summary=d.groupby('arm').agg(n=('arm','size'),pockets=('pocket_index','nunique'),reconstruction_rate=('reconstruction_num','mean'),connected_rate=('connected_num','mean'),clash_atom_fraction=('raw_pl_clash_atom_fraction','mean'),clash_energy=('raw_pl_clash_energy','mean'),min_distance=('raw_pl_min_distance','mean'),qed_connected=('qed','mean'),sa_connected=('sa_raw','mean'),actual_path=('actual_path_length','mean'),active_updates=('nonzero_correction_updates','mean'),internal_pair_rmsd_vs_prior=('internal_pair_rmsd_vs_prior','mean'),ligand_com_to_pocket_com=('ligand_com_to_pocket_com','mean'),contact_pairs_4A=('contact_pairs_4A','mean'),contact_pairs_6A=('contact_pairs_6A','mean'),ligand_contact_fraction_4A=('ligand_contact_fraction_4A','mean')).reindex(ARMS).reset_index();summary.to_csv(OUT/'arm_summary.csv',index=False)
def pair(a,b,m,reps=20000,seed=918):
 w=d.pivot_table(index=['block','pocket_index'],columns='arm',values=m,aggfunc='first');z=(w[a]-w[b]).rename('delta').reset_index().dropna();q=z.groupby('pocket_index').delta.mean().to_numpy();rng=np.random.default_rng(seed);bs=q[rng.integers(0,len(q),size=(reps,len(q)))].mean(1);return {'mean':float(q.mean()),'ci_low':float(np.quantile(bs,.025)),'ci_high':float(np.quantile(bs,.975)),'pockets':len(q)}
metrics=['raw_pl_clash_atom_fraction','raw_pl_clash_energy','connected_num','reconstruction_num','qed','sa_raw','actual_path_length','internal_pair_rmsd_vs_prior','ligand_com_to_pocket_com','contact_pairs_4A','contact_pairs_6A','ligand_contact_fraction_4A'];C=[]
for a,b in [('window_50_80_s035','uniform_peak'),('window_50_80_s035','prior_only')]:
 for m in metrics:C.append({'contrast':f'{a}_vs_{b}','metric':m,**pair(a,b,m)})
pd.DataFrame(C).to_csv(OUT/'paired_cluster_bootstrap.csv',index=False)
# concise confirmation figure
S=summary.set_index('arm');fig,ax=plt.subplots(1,3,figsize=(11,3.5));labels=['Prior','Uniform strong','Window .035'];colors=['#777','#b5443c','#315c8c']
for a,m,title in zip(ax,['clash_energy','clash_atom_fraction','internal_pair_rmsd_vs_prior'],['Final clash energy','Clashing atom fraction','Internal-distance change']):a.bar(range(3),S.loc[ARMS,m],color=colors);a.set_xticks(range(3),labels,rotation=18,ha='right');a.set_title(title)
fig.suptitle('Independent confirmation of development-selected window strength');fig.tight_layout();fig.savefig(OUT/'selected_strength_confirmation.png',dpi=300);fig.savefig(OUT/'selected_strength_confirmation.pdf')
report={'summary':summary.to_dict('records'),'paired_cluster_bootstrap':C,'interpretation_boundary':['independent of strength selection','raw generated coordinates','lower mean clash energy can coexist with more shallow clashing atoms','no docking or minimization']};(OUT/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False));print(summary.to_string(index=False));print(pd.DataFrame(C).to_string(index=False))
