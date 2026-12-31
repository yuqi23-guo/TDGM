import sys,pathlib,json,time,traceback,hashlib
import torch
REF=pathlib.Path('/root/autodl-tmp/tdgm_schedule_confirm_20260917');BASE=pathlib.Path('/root/autodl-tmp/tdgm_strength_confirm_20260918');sys.path.insert(0,str(REF))
import run_confirm as rc
ckpt=torch.load(REF/'500.pt',map_location='cpu');config=ckpt['config'];model=rc.api.get_model(config.model).cuda();model.load_state_dict(ckpt['model']);model.eval();sys.modules[type(model).__module__].tqdm=lambda it,**kw:it
blocks=sorted((REF/'results').glob('p*_s*_a*'));protocol={'stage':'independent_confirmation_of_dev_selected_strength','candidate':'window_50_80_s035','guidance_scale':.035,'guidance_start':200,'guidance_end':490,'states':len(blocks),'selection':'scale selected only on 20-pocket development grid; these 50 pockets were not used for strength selection','paired_references':str(REF/'results')};rc.savejson(BASE/'results'/'protocol.json',protocol)
for n,block in enumerate(blocks,1):
 dest=BASE/'results'/block.name/'window_50_80_s035';dest.mkdir(parents=True,exist_ok=True)
 if (dest/'result.json').exists():continue
 st=torch.load(block/'initial_state.pt',map_location='cpu');kw={k:(v.cuda() if torch.is_tensor(v) else v) for k,v in st['kwargs'].items()};params=rc.clones(kw);params.update(guidance_scale=.035,guidance_start=200,guidance_end=490);rc.restore(st['rng']);rec=rc.Recorder(model);pi=int(block.name.split('_')[0][1:]);sd=int(block.name.split('_')[1][1:]);attempt=int(block.name.split('_')[2][1:])
 row={'pocket_index':pi,'seed_group':sd,'attempt':attempt,'actual_seed':st['seed'],'arm':'window_50_80_s035','source_block':str(block),'initial_coordinate_sha256':rc.digest(kw['ligand_pos_init']),'initial_feature_sha256':rc.digest(kw['ligand_atom_type'])};t=time.time()
 try:
  with torch.no_grad():res=model.langevin_dynamics_sample(**params,audit_hook=rec)
  row.update(rc.metrics(res,kw,dest));row['sampling_ok']=True;row.update(scheduled_guidance_updates=30,nonzero_correction_updates=sum(x['actual_v_norm']>0 for x in rec.rows),nominal_budget=1.05,actual_path_length=sum(x['actual_v_norm'] for x in rec.rows));torch.save({'pos':res[0].cpu(),'pos_traj':res[1],'atom':res[2].cpu(),'atom_traj':res[3],'vectors':rec.vectors},dest/'trajectory.pt')
 except Exception as e:row.update(sampling_ok=False,error=type(e).__name__+': '+str(e));(dest/'traceback.txt').write_text(traceback.format_exc())
 row['seconds']=time.time()-t;rc.savejson(dest/'steps.json',rec.rows);rc.savejson(dest/'result.json',row);rc.savejson(BASE/'results'/'progress.json',{'completed':n,'total':len(blocks),'last':block.name});print('CONFIRM',n,len(blocks),block.name,row.get('connected'),flush=True)
rc.savejson(BASE/'results'/'COMPLETE.json',{'completed':len(blocks),'time':time.time()})
