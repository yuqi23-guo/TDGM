"""Reproduce the contrasts used in the text. --replay also checks the original sign-flip simulation.
Only the 24-group analysis is recomputed here. Earlier development and sensitivity records are separate.
"""
import argparse, csv, random
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
def data(file):
    with (root/'data'/file).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))
def close(a,b):
    np.testing.assert_allclose(a,b,atol=1e-7,rtol=0)
def interval(x):
    return np.array([x.mean(), *np.quantile(x[draws].mean(axis=1),[.025,.975])])
def signs(x):
    return [int((x>1e-8).sum()),int((abs(x)<=1e-8).sum()),int((x< -1e-8).sum())]

parser=argparse.ArgumentParser()
parser.add_argument('--replay',action='store_true',help='Recreate the archived Python RNG stream for 45 tests')
args=parser.parse_args()
panel=sorted(data('panel.csv'),key=lambda x:x['alias'])
assert len(panel)==24
draws=np.random.default_rng(20261215).integers(0,24,(10000,24))
factor={(r['arm'],r['pocket']):r for r in data('factorial_group_metrics_20261208.csv')}
tests=data('factorial_contrasts_20261208.csv')
metrics=['valid','completion','steric','joint','minpl','clash','bond','qed','qed_yield']
methods=['T4_late','T1_eq','T6_late_raw','T7_uniform_raw']
design={'late_minus_uniform_projected':[1,-1,0,0],
        'projected_minus_raw_late':[1,0,-1,0],
        'schedule_main_effect':[.5,-.5,.5,-.5],
        'projection_main_effect':[.5,.5,-.5,-.5],
        'schedule_by_projection_interaction':[1,-1,-1,1]}
rng=random.Random(20261208)
def replay(v):
    # Each archived test followed 10,000 group-bootstrap draws on the same stream.
    for _ in range(240000):
        rng.randrange(24)
    signs=np.fromiter((rng.random() for _ in range(50000*24)),float).reshape(50000,24)
    vals=np.where(signs<.5,v,-v).mean(axis=1)
    hits=np.count_nonzero(np.abs(vals)>=abs(v.mean())-1e-15)
    return (hits+1)/50001
res={}
for code,w in design.items():
    table=[r for r in tests if r['contrast']==code]
    assert [r['metric'] for r in table]==metrics
    p=np.array([float(r['p_signflip']) for r in table])
    order=p.argsort()
    adj=np.minimum.accumulate((9*p[order]/np.arange(1,10))[::-1])[::-1].clip(0,1)
    close(adj[np.argsort(order)],[float(r['p_fdr_bh']) for r in table])
    for line in table:
        k=line['metric']
        raw=np.array([[float(factor[m,a['alias']][k]) for a in panel] for m in methods])
        z=np.asarray(w)@raw
        close(z.mean(),float(line['estimate']))
        if args.replay:
            close(replay(z),float(line['p_signflip']))
        res[code,k]=interval(z)
        if k in ['joint','steric','bond']:
            print(code,k,np.round(interval(z),7),signs(z),'q',round(float(line['p_fdr_bh']),7))
print('45 effect estimates and five BH families checked. Sign-flip replay:',args.replay)
pair={(r['method'],r['group']):r for r in data('current24_group_means.csv')}
def vec(m,k):return np.array([float(pair[m,g['group']][k]) for g in panel])
ft=[r for r in data('current24_paired.csv') if r['method']=='TDGM-FT-all' and r['reference']=='TDGM']
assert len(ft)==7
for r in ft:
    field=r['metric']
    x=interval(vec('TDGM-FT-all',field)-vec('TDGM',field))
    close(x,[float(r[k]) for k in ('delta','ci_low','ci_high')])
    if field in ['bond','clash25']:x=-x[[0,2,1]]
    print('S11',field,np.round(x,6))
counts={r['method']:r for r in data('observed24_counts.csv')}
def num(name,field):return int(counts[name][field])
for m in counts:
    assert num(m,'valid')+num(m,'invalid')==432
    assert num(m,'valid_and_bond')==num(m,'joint')+num(m,'only_bond')
for name in ['TDGM','TDGM-late-raw','TDGM-uniform-projected','TDGM-uniform-raw','T0_prior','PFM-2026','TDGM-FT-all']:
    print(name,'steric, steric minus joint, joint',num(name,'steric'),num(name,'steric')-num(name,'joint'),num(name,'joint'))
assert [num(m,'steric')-num(m,'joint') for m in ['TDGM-uniform-projected','TDGM-late-raw','TDGM','T0_prior']]==[19,104,57,11]
assert [num(m,'joint') for m in ['TDGM','TDGM-uniform-projected','TDGM-late-raw','TDGM-uniform-raw']]==[130,136,83,129]
assert num('TDGM','joint')-num('T0_prior','joint')==12 and num('TDGM','steric')-num('T0_prior','steric')==58
assert signs(vec('TDGM','joint')-vec('TDGM-late-raw','joint'))==[16,8,0]
assert signs(vec('TDGM','steric')-vec('TDGM-uniform-projected','steric'))==[15,7,2]
assert signs(vec('TDGM','minpl')-vec('TDGM-uniform-projected','minpl'))==[24,0,0]
assert signs(vec('TDGM','clash25')-vec('TDGM-uniform-projected','clash25'))==[0,0,24]
z=np.rint(18*(vec('TDGM','valid')-vec('TDGM-uniform-projected','valid'))).astype(int)
weights=np.bincount(z-z.min())/24
prob=np.array([1.])
for _ in range(24):prob=np.convolve(prob,weights)
ll=(np.searchsorted(prob.cumsum(),.025)+24*z.min())/432
close(ll,-13/432)
dose={r['arm']:float(r['applied_dose']) for r in data('telemetry.csv')}
print('S8 validity exact lower bound',ll,'S5 uniform/late - 1',dose['T1_eq']/dose['T4_late']-1)
print('Current panel verified.')
