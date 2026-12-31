"""Check the 24-group summaries in Tables 1, S10 and S12. Run with Python and NumPy."""
import csv
from pathlib import Path
import numpy as np

base=Path(__file__).resolve().parent
def rows(name):
    with (base/'data'/name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
def close(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-7)
panel=sorted(rows('panel.csv'),key=lambda r:r['alias'])
keys=[r['group'] for r in panel]
assert len(set(keys))==len(keys)==24
assert sum(float(r['maxT'])==1 for r in panel)==22
means=rows('current24_group_means.csv')
index={(x['method'],x['group']): x for x in means}
assert len(index)==len(means)==264
fields=['valid','steric','joint','minpl','clash25','bond','qaw']
def values(arm,k):
    return np.array([float(index[(arm,g)][k] or 'nan') for g in keys])
summary=rows('current24_summary.csv')
assert len(summary)==11
endpoints={r['method']:r for r in rows('observed24_counts.csv')}
for row in summary:
    arm=row['method']
    assert int(row['attempts'])==432
    for k in fields:
        v=values(arm,k)
        close(np.nanmean(v),float(row[k]))
        if k in fields[:3]:
            n=int(row[k+'_n'])
            close(v.sum()*18,n)
            assert n==int(endpoints[arm][k])
    d=endpoints[arm]
    assert sum(int(d[t]) for t in ['invalid','valid_unmeasured','neither','only_bond','only_steric','joint'])==432
    assert int(d['valid_and_bond'])==int(d['only_bond'])+int(d['joint'])
print('Table 1 and S10 counts checked for 11 conditions and 24 groups.')
idx=np.random.default_rng(20261215).integers(0,24,(10000,24))
names={'T4_late':'TDGM','T6_late_raw':'TDGM-late-raw','T1_eq':'TDGM-uniform-projected','T0_prior':'T0_prior','T7_uniform_raw':'TDGM-uniform-raw'}
def effect(y):
    return (y.mean(),*np.quantile(y[idx].mean(axis=1),[.025,.975]))
n=0
for r in rows('contrasts.csv'):
    if r['arm']!='T4_late':continue
    k='clash25' if r['metric']=='clash' else r['metric']
    d=values(names[r['arm']],k)-values(names[r['reference']],k)
    close(effect(d), [float(r[t]) for t in ('delta','low','high')])
    assert [(d>1e-8).sum(),(abs(d)<1e-8).sum(),(d< -1e-8).sum()]==[int(r[t]) for t in ('up','flat','down')]
    if k=='joint':
        print(r['arm'], 'minus',r['reference'], 'in pp',np.round(np.array(effect(d))*100,2))
    n+=1
assert n==21
print('S12 verified for all 21 rows.')
for r in rows('factorial_group_metrics_20261208.csv'):
    group=next(p['group'] for p in panel if p['alias']==r['pocket'])
    for k,raw in zip(fields,('valid','steric','joint','minpl','clash','bond','qed_yield')):
        close(float(r[raw]),float(index[names[r['arm']],group][k]))
x=rows('telemetry_group_metrics_20261208.csv')
for row in rows('telemetry.csv'):
    z=[r for r in x if r['arm']==row['arm']]
    assert len(z)==24
    for k in ('raw_cosine','safe_cosine','raw_dose','applied_dose','conflict_rate','dose_retention'):
        close(np.mean([float(r[k]) for r in z]),float(row[k]))
print('Factorial group data and S5 diagnostics verified.')
for field in ('valid','steric','joint','minpl','clash25','bond'):
    lp,up,lr,ur=[values(names[a],field) for a in ['T4_late','T1_eq','T6_late_raw','T7_uniform_raw']]
    for contrast,d in [('schedule_main_effect',(lp+lr-up-ur)/2),('projection_main_effect',(lp+up-lr-ur)/2),('schedule_by_projection_interaction',lp-lr-up+ur)]:
        old=next(r for r in rows('factorial_contrasts_20261208.csv') if r['contrast']==contrast and r['metric']==('clash' if field=='clash25' else field))
        close(float(old['estimate']),d.mean())
        print('S4',field,contrast,np.round(effect(d),5))
