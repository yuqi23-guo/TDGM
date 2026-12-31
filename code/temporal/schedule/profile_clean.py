import sys,pathlib,time,random,json
import numpy as np,pandas as pd,torch
BASE=pathlib.Path('/root/autodl-tmp/tdgm_schedule_confirm_20260917')
sys.path.insert(0,str(BASE))
import run_confirm as rc
OUT=pathlib.Path('/root/autodl-tmp/tdgm_clean_profile_20260918')
ARMS={'prior_only':(0.,0,999),'uniform_peak':(.01,0,999),'uniform_budget30':(.003,0,999),'window_50_80':(.01,200,490)}
ckpt=torch.load(BASE/'500.pt',map_location='cpu');config=ckpt['config'];info=rc.api.get_dataset_info('crossdock_pocket',False)
model=rc.api.get_model(config.model).cuda();model.load_state_dict(ckpt['model']);model.eval()
module=sys.modules[type(model).__module__];module.tqdm=lambda it,**kw:it
pockets=json.loads((BASE/'pockets.json').read_text())[:20];seeds=[2021,2022,2023]
# Full-sampler warmups, excluded.
kw0=rc.make_batch(pockets[0],999001,info,config)
for scale,lo,hi in [ARMS['prior_only'],ARMS['uniform_peak']]:
 p=rc.clones(kw0);p.update(guidance_scale=scale,guidance_start=lo,guidance_end=hi)
 torch.cuda.synchronize()
 with torch.no_grad(): model.langevin_dynamics_sample(**p)
torch.cuda.synchronize()
rows=[]
for pi,pdb in enumerate(pockets):
 for sd in seeds:
  actual_seed=sd*100000+pi*100
  kw=rc.make_batch(pdb,actual_seed,info,config);rng=rc.state()
  arms=list(ARMS);random.Random(actual_seed+918).shuffle(arms)
  for arm in arms:
   scale,lo,hi=ARMS[arm];p=rc.clones(kw);p.update(guidance_scale=scale,guidance_start=lo,guidance_end=hi)
   rc.restore(rng);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();base_mem=torch.cuda.memory_allocated();torch.cuda.synchronize();t0=time.perf_counter()
   with torch.no_grad(): res=model.langevin_dynamics_sample(**p)
   torch.cuda.synchronize();elapsed=time.perf_counter()-t0
   rows.append({'pocket_index':pi,'pocket':pdb,'seed_group':sd,'actual_seed':actual_seed,'arm':arm,'seconds':elapsed,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'incremental_peak_bytes':torch.cuda.max_memory_allocated()-base_mem})
   pd.DataFrame(rows).to_csv(OUT/'clean_profile_rows.csv',index=False)
   print('PROFILE',len(rows),len(pockets)*len(seeds)*len(ARMS),pi,sd,arm,round(elapsed,4),flush=True)
d=pd.DataFrame(rows)
summary=d.groupby('arm').agg(n=('seconds','size'),mean_seconds=('seconds','mean'),median_seconds=('seconds','median'),q25_seconds=('seconds',lambda x:x.quantile(.25)),q75_seconds=('seconds',lambda x:x.quantile(.75)),mean_incremental_peak_mb=('incremental_peak_bytes',lambda x:x.mean()/2**20)).reset_index()
# Pocket-cluster bootstrap of paired time contrasts.
def contrast(a,b,reps=20000,seed=5543):
 w=d.pivot_table(index=['pocket_index','seed_group'],columns='arm',values='seconds',aggfunc='first')
 q=(w[a]-w[b]).groupby('pocket_index').mean().dropna().to_numpy();rng=np.random.default_rng(seed);bs=q[rng.integers(0,len(q),size=(reps,len(q)))].mean(1)
 ratio=d[d.arm==a].seconds.mean()/d[d.arm==b].seconds.mean()
 return {'a':a,'b':b,'mean_difference_seconds':float(q.mean()),'ci_low':float(np.quantile(bs,.025)),'ci_high':float(np.quantile(bs,.975)),'ratio_of_mean_seconds':float(ratio),'speedup_b_over_a':float(1/ratio),'pockets':len(q)}
report={'protocol':{'pockets':len(pockets),'seeds':seeds,'states':len(pockets)*len(seeds),'warmups':2,'audit_hook':False,'cuda_synchronize':True,'randomized_arm_order':True},'summary':summary.to_dict('records'),'contrasts':[contrast('window_50_80','uniform_budget30'),contrast('window_50_80','uniform_peak'),contrast('uniform_budget30','prior_only'),contrast('window_50_80','prior_only')]}
summary.to_csv(OUT/'clean_profile_summary.csv',index=False);(OUT/'clean_profile_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
