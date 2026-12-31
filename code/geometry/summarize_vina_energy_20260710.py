import csv, math
from pathlib import Path
from collections import defaultdict
ROOT=Path('/root/autodl-tmp/PMDM/experiments/valid100_all_models_1000_recalc_20260710')
vina=ROOT/'vina_all_modes/vina_all_modes_results.csv'
energy=ROOT/'physics_energy/physics_energy_metrics_summary.csv'
energy_robust=ROOT/'physics_energy/physics_energy_metrics_robust_summary_4models.csv'
out_vina=ROOT/'vina_all_modes/vina_all_modes_summary.csv'
out_combined=ROOT/'valid100_all_models_1000_vina_energy_summary_20260710.csv'

def fnum(v):
    try:
        x=float(v); return x if math.isfinite(x) else None
    except Exception:
        return None

def mean(xs):
    xs=[x for x in xs if x is not None]
    return sum(xs)/len(xs) if xs else ''

def std(xs):
    xs=[x for x in xs if x is not None]
    if len(xs)<2: return ''
    m=sum(xs)/len(xs)
    return math.sqrt(sum((x-m)**2 for x in xs)/(len(xs)-1))

def minv(xs):
    xs=[x for x in xs if x is not None]
    return min(xs) if xs else ''

def maxv(xs):
    xs=[x for x in xs if x is not None]
    return max(xs) if xs else ''
rows=list(csv.DictReader(vina.open()))
methods=[]
for r in rows:
    if r['method'] not in methods: methods.append(r['method'])
summary=[]
for m in methods:
    g=[r for r in rows if r['method']==m]
    row={'method':m,'N':len(g),'pockets':len(set(r['pocket'] for r in g))}
    for label,col,status_col in [('vina_score_only','score_only','score_only_status'),('vina_local_only','local_only','local_only_status'),('vina_dock','dock','dock_status')]:
        vals=[fnum(r[col]) for r in g if r[status_col]=='ok']
        row[label+'_count']=len(vals)
        row[label+'_mean']=mean(vals)
        row[label+'_std']=std(vals)
        row[label+'_min']=minv(vals)
        row[label+'_max']=maxv(vals)
    row['all_three_ok_count']=sum(1 for r in g if r['score_only_status']=='ok' and r['local_only_status']=='ok' and r['dock_status']=='ok')
    summary.append(row)
fields=list(summary[0].keys())
with out_vina.open('w', newline='') as f:
    w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(summary)
# Compact combined: vina + selected energy/robust columns.
energy_rows={r['method']:r for r in csv.DictReader(energy.open())}
robust_rows={r['method']:r for r in csv.DictReader(energy_robust.open())}
combined=[]
for row in summary:
    m=row['method']
    e=energy_rows.get(m,{})
    rb=robust_rows.get(m,{})
    c=dict(row)
    for col in ['QED','LogP','MolWt','bond_mse','ligand_clash_rate','internal_vdw_clash_rate','contact_ratio','clash_rate','center_dist_norm','min_pl_dist','UFF_strain_per_heavy','UFF_opt_rmsd','MMFF_strain_per_heavy','MMFF_opt_rmsd']:
        if col in e: c['energy_'+col]=e[col]
    for col in ['UFF_strain_per_heavy_median','UFF_strain_per_heavy_p90','MMFF_strain_per_heavy_median','MMFF_strain_per_heavy_p90','UFF_strain_gt100_frac','MMFF_strain_gt100_frac']:
        if col in rb: c['robust_'+col]=rb[col]
    combined.append(c)
fields=[]
for r in combined:
    for k in r:
        if k not in fields: fields.append(k)
with out_combined.open('w', newline='') as f:
    w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(combined)
print('WROTE', out_vina)
print('WROTE', out_combined)
for r in summary:
    print(r['method'], 'N', r['N'], 'dock_mean', r['vina_dock_mean'], 'score_only_mean', r['vina_score_only_mean'], 'local_mean', r['vina_local_only_mean'])
