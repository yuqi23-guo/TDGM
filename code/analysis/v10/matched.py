"""Reconcile 1,728 request records with all 96 archived group rows and the six illustrated requests."""
from pathlib import Path
import csv
import itertools
from collections import Counter
import numpy as np

BASE=Path(__file__).resolve().parent
def read(name):
    with (BASE/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
U,UP,L,T='Uniform','Uniform with projection','Late without projection','TDGM'
arms={'T7_uniform_raw':U,'T1_eq':UP,'T6_late_raw':L,'T4_late':T}
order=[U,UP,L,T]
def key(r): return (r['pdb'],int(r['seed']),int(r['request']))
def status(r):
    if int(r['valid'])==0:return 0
    return 1+int(float(r['bond_MAE_A'])<=0.10)+2*int(float(r['minPL_A'])>=2.)
def case_d():
    """Get the four unrounded outcomes for the request illustrated in Fig. 3d and tabulated in Fig. S4C."""
    focus={key(r) for r in read('case_data/cases.csv') if r['panel']=='D'}
    assert focus=={('4YHJ',2022,4)}
    records=[r for r in read('data/matched_requests.csv') if key(r) in focus]
    arms_d={r['condition']:r for r in records}
    assert len(records)==4 and set(arms_d)==set(order)
    assert [status(arms_d[a]) for a in order]==[3,3,3,4]
    assert [round(float(arms_d[a]['minPL_A']),3) for a in order]==[2.768,2.771,2.775,2.782]
    assert [round(float(arms_d[a]['bond_MAE_A']),3) for a in order]==[.129,.128,.101,.065]
    values=[]
    for timing,unproj,proj in [('Uniform',U,UP),('Late',L,T)]:
        first,second=arms_d[unproj],arms_d[proj]
        diff=float(second['bond_MAE_A'])-float(first['bond_MAE_A'])
        values.append((timing,first,second,diff))
    assert [round(v[-1],3) for v in values]==[-.001,-.036]
    return values

def evaluate():
    rows=read('data/matched_requests.csv')
    panel=[r['alias'].split('_')[1].upper() for r in read('data/panel.csv')]
    keys=list(itertools.product(panel,range(2021,2024),range(1,7)))
    lookup={(key(r),r['condition']):r for r in rows}
    assert len(rows)==len(lookup)==1728 and set(lookup)==set(itertools.product(keys,order))
    for r in rows:
        assert int(r['steric'])==(status(r)>=3) and int(r['joint'])==(status(r)==4)
    groups=read('data/factorial_group_metrics_20261208.csv')
    assert len({(r['arm'],r['pocket']) for r in groups})==96
    for r in groups:
        name=r['pocket'].split('_')[1].upper()
        arm=arms[r['arm']]
        sub=[lookup[k,arm] for k in keys if k[0]==name]
        assert len(sub)==int(r['attempts'])==18
        for v,x in [('valid','valid'),('steric','steric'),('joint','joint'),('minpl','minPL_A'),('bond','bond_MAE_A')]:
            vals=[float(s[x]) for s in sub if s[x]!='']
            assert abs(np.mean(vals)-float(r[v]))<1e-7,(name,arm,v,vals,r[v])
    examples=read('case_data/cases.csv')
    assert len(examples)==18 and len(set(map(key,examples)))==6
    assert len(set(r['pdb'] for r in examples))==5
    for r in examples:
        a=lookup[key(r),r['condition']]
        assert all(a[k]==r[k] for k in ('valid','joint','minPL_A','bond_MAE_A'))
    selection=read('case_data/selection.csv')
    assert len(selection)==432 and set(map(key,selection))==set(keys)
    verified=[key(r) for r in selection if int(r['complete_local_match'])]
    assert len(verified)==20
    audit=read('case_data/match_audit.csv')
    local={(key(r),r['condition']):r for r in audit}
    assert len(local)==len(audit)==68
    for (k,arm),stored in local.items():
        assert arm in (UP,L,T)
        for field,limit in [('qed',1e-5),('minpl',1e-4),('bond',1.5e-4),('clash25',1e-8)]:
            assert abs(float(stored['recomputed_'+field])-float(stored['ledger_'+field]))<limit
        for name,field in [('minPL_A','minpl'),('bond_MAE_A','bond')]:
            assert abs(float(lookup[k,arm][name])-float(stored['ledger_'+field]))<1e-7
    assert set(verified)=={k for k in keys if all((k,c) in local for c in (UP,L,T))}
    for r in examples:
        stored=local[key(r),r['condition']]
        assert all(stored[f]==r[f] for f in ('structure_sha256','pocket_sha256','source_file'))
        assert all(stored['ledger_'+f]==r[f] for f in ('qed','clash25'))
    for r in selection:
        assert [int(r[f]) for f in ('uniform_projected','late_no_projection','tdgm')]==[status(lookup[key(r),c]) for c in (UP,L,T)]
        assert r['figure_panel']==next((a['panel'] for a in examples if key(a)==key(r)),'')
    for arm,previous,count in [(UP,2,2),(L,3,4)]:
        assert sum(status(lookup[k,arm])==previous and status(lookup[k,T])==4 for k in verified)==count
    qualifying=[k for k in verified if status(lookup[k,L])==3 and status(lookup[k,T])==4]
    def reduction(k):
        return float(lookup[k,L]['bond_MAE_A'])-float(lookup[k,T]['bond_MAE_A'])
    by_pocket={max((k for k in qualifying if k[0]==code),key=reduction) for code in {k[0] for k in qualifying}}
    assert by_pocket=={key(examples[6]),key(examples[12])}
    for j,transition in enumerate([(2,4),(2,4),(3,4),(3,4),(3,4),(3,3)]):
        k=key(examples[j*3])
        assert k in verified and examples[j*3]['panel']==chr(65+j)
        assert (status(lookup[k,UP if j<2 else L]),status(lookup[k,T]))==transition
        if j==3:
            assert [status(lookup[k,arm]) for arm in order]==[3,3,3,4] and k[:2]==key(examples[6])[:2]
            assert [round(float(lookup[k,arm]['bond_MAE_A']),3) for arm in order]==[.129,.128,.101,.065]
    case_d()
    only_tdgm=[k for k in keys if [int(lookup[k,a]['joint']) for a in order]==[0,0,0,1]]
    assert len(only_tdgm)==3
    assert {k for k in only_tdgm if all(status(lookup[k,a])>=3 for a in order)}=={('4YHJ',2022,4),('3U9F',2022,1)}
    matrices=[]
    for source,dest in ((UP,T),(L,T),(U,UP)):
        mat=np.zeros((5,5),dtype=int)
        for k in keys:mat[status(lookup[k,source]),status(lookup[k,dest])]+=1
        assert mat.sum()==432
        matrices.append(mat)
    assert [tuple((int(x[:-1,-1].sum()),int(x[-1,:-1].sum()))) for x in matrices]==[(21,27),(48,1),(10,3)]
    assert [x[2,4] for x in matrices]==[13,0,0]
    assert [x[3,4] for x in matrices]==[4,47,10]
    assert matrices[1][3,3]==54 and matrices[0][4,3]==21 and matrices[1][4,4]==82
    assert matrices[0][1,3]==15
    return matrices
if __name__=='__main__':
    for timing,first,second,d in case_d():
        print('Figure S4C',timing,'minPL, bond MAE, joint',[(r['minPL_A'],r['bond_MAE_A'],r['joint']) for r in (first,second)],'delta MAE',d)
    for name,m in zip(('Projected timing','Projection when late','Projection when uniform'),evaluate()):
        print(name)
        print(m)
        print('Gained',m[:-1,-1].sum(),'Lost',m[-1,:-1].sum(),'Net',m[:,-1].sum()-m[-1,:].sum())
