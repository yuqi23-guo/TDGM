import os,sys,pathlib,json,random,time,hashlib,argparse,traceback,inspect,textwrap,ast
sys.dont_write_bytecode=True
BASE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'source'))
os.chdir(BASE/'source')
import numpy as np,torch
from rdkit import Chem,RDLogger
from rdkit.Chem import QED,Descriptors,AllChem
RDLogger.DisableLog('rdApp.*')
import sample_for_pdb as api
from evaluation import sascorer
ARMS={'prior_only':(0.,0,999),'prior_shadow':(0.,0,999),'uniform_peak':(.01,0,999),'uniform_budget30':(.003,0,999),'window_50_80':(.01,200,490)}
def seed(s):
 random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
def state():return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}
def restore(s):
 random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch']);torch.cuda.set_rng_state_all(s['cuda'])
def clones(d):return {k:v.clone() if torch.is_tensor(v) else v for k,v in d.items()}
def savejson(p,x):
 q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,indent=2,allow_nan=False));q.replace(p)
def digest(t):return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()
def make_batch(pdb,s,info,config):
 seed(s)
 transform=api.Compose([api.LigandCountNeighbors(),api.FeaturizeProteinAtom(config.dataset.name,pocket=True),api.FeaturizeLigandAtom(config.dataset.name,pocket=True),api.CountNodesPerGraph(),api.GetAdj(only_prot=True)])
 data=transform(api.pdb_to_pocket_data(str(pdb),None))
 dl,_=api.construct_dataset_pocket(1,1,info,20,20,None,None,data.protein_atom_feature.float(),data.protein_atom_feature_full.float(),data.protein_pos,data.protein_bond_index)
 batch=api.Batch.from_data_list(dl[0],follow_batch=api.FOLLOW_BATCH).to('cuda')
 kw=dict(ligand_atom_type=batch.ligand_atom_feature.float(),ligand_pos_init=batch.ligand_pos,ligand_bond_index=batch.ligand_bond_index,ligand_bond_type=batch.ligand_bond_type,ligand_num_node=batch.ligand_num_node,ligand_batch=batch.ligand_atom_feature_batch,protein_atom_type=batch.protein_atom_feature,protein_atom_feature_full=batch.protein_atom_feature_full,protein_pos=batch.protein_pos,protein_bond_index=batch.protein_bond_index,protein_backbone_mask=None,protein_batch=batch.protein_atom_feature_full_batch,num_graphs=1,extend_order=False,n_steps=100,step_lr=1e-6,w_global_pos=1.,w_global_node=1.,w_local_pos=1.,w_local_node=1.,global_start_sigma=float('inf'),sampling_type='generalized',eta=1.,grad_mode='projected',clash_cutoff=1.8,atom_prior_scale=1.,context=None)
 return kw
class Recorder:
 def __init__(self,model):self.rows=[];self.vectors=[];self.model=model
 def __call__(self,i,j,x,proposal,accepted,u,p,at,an):
  with torch.enable_grad():
   y=proposal.detach().clone().requires_grad_(True)
   dist=torch.cdist(y,p.detach());E=torch.relu(1.8-dist).square().mean()
   g=torch.autograd.grad(E,y)[0];g=torch.nan_to_num(g)
   v=-.01*(g/g.norm(dim=-1,keepdim=True).clamp(min=1e-6)).clamp(-1,1)
  actual=accepted-proposal;nu=float(u.norm());nv=float(v.norm());dot=float((u*v).sum())
  after=torch.relu(1.8-torch.cdist(accepted,p)).square().mean()
  self.rows.append({'k':len(self.rows),'i':int(i),'j':int(j),'sigma':float(((1-self.model.alphas[i])/self.model.alphas[i]).sqrt()),'energy_before':float(E.detach()),'energy_after':float(after),'u_norm':nu,'candidate_v_norm_at_001':nv,'actual_v_norm':float(actual.norm()),'candidate_cosine':dot/(nu*nv) if nu>1e-12 and nv>1e-12 else None,'negative_component':max(0.,-dot/nu) if nu>1e-12 else None,'type_step_rms':float((an-at).square().mean().sqrt())})
  self.vectors.append({'i':int(i),'x':x.detach().cpu(),'proposal':proposal.detach().cpu(),'u':u.detach().cpu(),'v_candidate':v.detach().cpu(),'v_actual':actual.detach().cpu()})
def metrics(result,kw,dest):
 pos,traj,atoms,atr=result
 row={'finite':bool(torch.isfinite(pos).all() and torch.isfinite(atoms).all()),'reconstruction_ok':False,'connected':False,'qed':None,'sa_raw':None,'mol_weight':None,'mmff94_raw_energy':None}
 if not row['finite']:return row
 dist=torch.cdist(pos,kw['protein_pos'])
 row.update(raw_pl_clash_atom_fraction=float((dist.min(1).values<1.8).float().mean()),raw_pl_min_distance=float(dist.min()),raw_pl_clash_energy=float(torch.relu(1.8-dist).square().mean()))
 p=pos.detach().cpu();a=atoms.detach().cpu()
 try:
  elements=torch.tensor([int(api.atomic_numbers_crossdock[m]) for m in torch.argmax(a[:,:8],dim=1)])
  inds=torch.argmax(a[:,8:],dim=1);ind=torch.zeros((len(p),len(api.ATOM_FAMILIES)),dtype=torch.int64)
  for n,k in enumerate(inds):ind[n,k]=1
  mol=api.reconstruct_from_generated(p,elements,ind)
  sm=api.mol2smiles(mol)
  if sm is None:raise ValueError('No SMILES after reconstruction')
  row.update(reconstruction_ok=True,connected='.' not in sm,smiles=sm,heavy_atoms=int(mol.GetNumHeavyAtoms()))
  w=Chem.SDWriter(str(dest/'molecule.sdf'));w.write(mol);w.close()
  if row['connected']:
   for name,fn in [('qed',QED.qed),('sa_raw',sascorer.calculateScore),('mol_weight',Descriptors.MolWt)]:
    try:row[name]=float(fn(mol))
    except Exception as e:row[name+'_error']=str(e)
   try:
    props=AllChem.MMFFGetMoleculeProperties(mol,mmffVariant='MMFF94')
    if props is not None:
     ff=AllChem.MMFFGetMoleculeForceField(mol,props)
     if ff is not None:row['mmff94_raw_energy']=float(ff.CalcEnergy())
   except Exception as e:row['mmff_error']=str(e)
 except Exception as e:row['reconstruction_error']=type(e).__name__+': '+str(e)
 return row
def run(args):
 out=BASE/('smoke' if args.smoke else 'results');out.mkdir(exist_ok=True)
 ckpt=torch.load(BASE/'500.pt',map_location='cpu');config=ckpt['config'];info=api.get_dataset_info('crossdock_pocket',False)
 model=api.get_model(config.model).cuda();model.load_state_dict(ckpt['model']);model.eval()
 # Avoid progress-bar flooding; sampling arithmetic is unchanged.
 module=sys.modules[type(model).__module__];module.tqdm=lambda it,**kw:it
 pockets=json.loads((BASE/'pockets.json').read_text());pockets=pockets[:1] if args.smoke else pockets
 seeds=[2021] if args.smoke else [2021,2022,2023];count=1
 protocol={'stage':'frozen_schedule_independent_confirmation','pockets':pockets,'seeds':seeds,'attempts_per_seed':count,'n_steps':100,'atoms':20,'atom_prior_scale':1,'arms':ARMS,'attempts_total':len(pockets)*len(seeds)*count*len(ARMS),'selection':'50 new target directories excluded from all development targets; outcome-blind quantile selection; held out from schedule selection but training-split status unavailable','metrics':'raw coordinates; paired full-trajectory schedules; no docking or minimization in this stage','primary_contrasts':['window_50_80 vs uniform_budget30'],'budget_definition':'nominal sum of per-step scale; realized correction path reported separately','observer_tolerance':'1e-4 Angstrom on fixed-output replay; first new pocket produced 2.34e-5 Angstrom while RNG and atom features were exact'}
 savejson(out/'protocol.json',protocol)
 if args.smoke:
  kw=make_batch(pockets[0],2021,info,config);kw.update(guidance_scale=0.,guidance_start=0,guidance_end=999)
  rng=state();original=ast.parse((BASE/'MDM_original.py').read_text());method=next(n for n in ast.walk(original) if isinstance(n,ast.FunctionDef) and n.name=='langevin_dynamics_sample')
  ns=module.__dict__.copy();exec(compile(ast.Module(body=[method],type_ignores=[]),'<original sampler>','exec'),ns)
  checks=[]
  for scale in [0.,.01]:
   kw.update(guidance_scale=scale,guidance_start=700,guidance_end=999)
   original_net=model.net;net_outputs=[]
   def capture_net(*aa,**kk):
    val=original_net(*aa,**kk);net_outputs.append(val);return val
   object.__setattr__(model,'net',capture_net)
   restore(rng)
   with torch.no_grad():ref=ns['langevin_dynamics_sample'](model,**clones(kw))
   cpu_after_ref=torch.get_rng_state();cuda_after_ref=torch.cuda.get_rng_state_all()
   replay=iter(net_outputs)
   object.__setattr__(model,'net',lambda *aa,**kk:next(replay))
   restore(rng);rec=Recorder(model)
   with torch.no_grad():test=model.langevin_dynamics_sample(**clones(kw),audit_hook=rec)
   object.__setattr__(model,'net',original_net)
   err=max(float((x-y).abs().max()) for x,y in zip(ref[1],test[1]));err_atom=float((ref[2]-test[2]).abs().max())
   same_rng=torch.equal(cpu_after_ref,torch.get_rng_state()) and all(torch.equal(a,b) for a,b in zip(cuda_after_ref,torch.cuda.get_rng_state_all()))
   checks.append({'guidance_scale':scale,'test':'fixed network output replay isolates observer from CUDA network nondeterminism','max_trajectory_difference':err,'max_atom_feature_difference':err_atom,'frames':len(rec.rows),'rng_unchanged':same_rng,'float32_tolerance':1e-4,'pass':err<1e-4 and err_atom<1e-5 and len(rec.rows)==100 and same_rng})
  savejson(out/'observer_replay_equivalence.json',checks);assert all(x['pass'] for x in checks),checks

 complete=0
 for pi,pdb in enumerate(pockets):
  for sd in seeds:
   for attempt in range(count):
    actual_seed=sd*100000+pi*100+attempt
    kw=make_batch(pdb,actual_seed,info,config);rng=state()
    block=out/f'p{pi:02d}_s{sd}_a{attempt:02d}';block.mkdir(exist_ok=True)
    torch.save({'kwargs':{k:v.detach().cpu() if torch.is_tensor(v) else v for k,v in kw.items()},'rng':rng,'seed':actual_seed},block/'initial_state.pt')
    # Ordering uses a separate RNG, never the diffusion RNG.
    arms=list(ARMS);random.Random(actual_seed+17).shuffle(arms)
    for arm in arms:
     dest=block/arm;dest.mkdir(exist_ok=True)
     if (dest/'result.json').exists():complete+=1;continue
     scale,lo,hi=ARMS[arm];params=clones(kw);params.update(guidance_scale=scale,guidance_start=lo,guidance_end=hi)
     rec=Recorder(model);restore(rng);start=time.time()
     row={'pocket_index':pi,'pocket':pdb,'seed_group':sd,'attempt':attempt,'actual_seed':actual_seed,'arm':arm,'initial_coordinate_sha256':digest(kw['ligand_pos_init']),'initial_feature_sha256':digest(kw['ligand_atom_type'])}
     try:
      with torch.no_grad():res=model.langevin_dynamics_sample(**params,audit_hook=rec)
      row.update(metrics(res,kw,dest));row['sampling_ok']=True
      expected=sum(lo<=i<=hi for i in range(0,1000,10)) if scale else 0
      row.update(scheduled_guidance_updates=expected,nonzero_correction_updates=sum(x['actual_v_norm']>0 for x in rec.rows),nominal_budget=scale*expected,actual_path_length=sum(x['actual_v_norm'] for x in rec.rows))
      assert len(rec.rows)==100
      torch.save({'pos':res[0].cpu(),'pos_traj':res[1],'atom':res[2].cpu(),'atom_traj':res[3],'vectors':rec.vectors},dest/'trajectory.pt')
     except Exception as e:
      row.update(sampling_ok=False,error=type(e).__name__+': '+str(e));(dest/'traceback.txt').write_text(traceback.format_exc())
     row['seconds']=time.time()-start
     savejson(dest/'steps.json',rec.rows);savejson(dest/'result.json',row)
     complete+=1;savejson(out/'progress.json',{'completed':complete,'total':protocol['attempts_total'],'last':{k:row[k] for k in ['pocket_index','arm','seed_group','attempt']},'time':time.time()})
     print('FINISHED',complete,protocol['attempts_total'],pi,sd,attempt,arm,row.get('connected'),row.get('error',''),flush=True)
 savejson(out/'COMPLETE.json',{'completed':complete,'time':time.time()})
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');run(parser.parse_args())
