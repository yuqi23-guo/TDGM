import csv
from pathlib import Path
import math

INP = Path('/root/autodl-tmp/PMDM/experiments/valid100_all_models_1000_recalc_20260710/physics_energy/physics_energy_metrics_per_molecule.csv')
OUT = Path('/root/autodl-tmp/PMDM/experiments/valid100_all_models_1000_recalc_20260710/physics_energy/physics_energy_metrics_robust_summary_4models.csv')
MEAN_METRICS = ['bond_mse','bond_length_outlier_frac','small_angle_frac','ligand_clash_rate','internal_vdw_clash_rate','contact_ratio','clash_rate','center_dist_norm','min_pl_dist','QED','LogP','TPSA','HBD','HBA','RotBonds','Fsp3','hetero_atom_frac','ring_count','non_5_6_ring_frac','has_macrocycle']
ROBUST_METRICS = ['UFF_strain_per_heavy','UFF_opt_rmsd','MMFF_strain_per_heavy','MMFF_opt_rmsd','UFF_opt_E_per_heavy','MMFF_opt_E_per_heavy','UFF_E_per_heavy','MMFF_E_per_heavy']

def fnum(v):
    try:
        x=float(v)
        return x if math.isfinite(x) else None
    except Exception:
        return None

def mean(xs):
    xs=[x for x in xs if x is not None]
    return sum(xs)/len(xs) if xs else ''

def quantile(xs, q):
    xs=sorted(x for x in xs if x is not None)
    if not xs: return ''
    pos=(len(xs)-1)*q
    lo=int(math.floor(pos)); hi=int(math.ceil(pos))
    if lo==hi: return xs[lo]
    return xs[lo]*(hi-pos)+xs[hi]*(pos-lo)
rows=list(csv.DictReader(INP.open()))
methods=[]
for r in rows:
    if r['method'] not in methods: methods.append(r['method'])
out=[]
for m in methods:
    g=[r for r in rows if r['method']==m]
    row={'method':m,'N':len(g),'pockets':len(set(r['pocket'] for r in g))}
    for metric in MEAN_METRICS:
        row[metric+'_mean']=mean([fnum(r.get(metric,'')) for r in g])
    for metric in ROBUST_METRICS:
        vals=[fnum(r.get(metric,'')) for r in g]
        row[metric+'_median']=quantile(vals,0.5)
        row[metric+'_p90']=quantile(vals,0.9)
    row['UFF_strain_gt100_frac']=mean([1.0 if (fnum(r.get('UFF_strain_per_heavy','')) or 0)>100 else 0.0 for r in g])
    row['MMFF_strain_gt100_frac']=mean([1.0 if (fnum(r.get('MMFF_strain_per_heavy','')) or 0)>100 else 0.0 for r in g])
    out.append(row)
fields=list(out[0].keys())
with OUT.open('w', newline='') as f:
    w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(out)
print('WROTE', OUT)
