"""Check both geometric criteria for six matched requests and the labelled lengths in Figure 3."""
import csv, hashlib
from rdkit.Chem import QED
from pathlib import Path
import numpy as np
from rdkit import Chem

home=Path(__file__).resolve().parent/'case_data'

def target(b):
    pair=tuple(sorted([b.GetBeginAtom().GetSymbol(),b.GetEndAtom().GetSymbol()]))
    order=b.GetBondTypeAsDouble()
    if order==1.5: return 1.39
    if order==3: return 1.16 if 'N' in pair else 1.20
    if order==2: return {('C','O'):1.23,('C','N'):1.28,('C','C'):1.34}.get(pair,1.30)
    return {('C','C'):1.54,('C','N'):1.47,('C','O'):1.43,('C','S'):1.82,('C','F'):1.35,('C','Cl'):1.79}.get(pair,1.50)
with (home/'cases.csv').open(encoding='utf-8') as handle:
    rows=list(csv.DictReader(handle))
assert len(rows)==18
for j in range(6):
    group=rows[j*3:j*3+3]
    assert len({(r['pdb'],r['seed'],r['request']) for r in group})==1
    assert len({r['structure_sha256'] for r in group})==3
    assert all(bool(r['coordinate_sha256'])==(j in (0,2,5)) for r in group)
    raw_graphs=[]
    assert [r['condition'] for r in group]==['Uniform with projection','Late without projection','TDGM']
    assert {r['panel'] for r in group}=={chr(65+j)}
    assert all(r['folder']==['4XLI','5W2G','4YHJ','4YHJ_2','3G51','5TJN'][j] for r in group)
    graphs=set()
    for k,r in enumerate(group,1):
        folder=home/r['folder']
        m=Chem.MolFromMolFile(str(folder/f'view{k}.mol'))
        assert m is not None
        graphs.add(Chem.MolToSmiles(m,isomericSmiles=False))
        xyz=m.GetConformer().GetPositions()
        source=folder/f'view{k}.sdf'
        for path,field in [(source,'structure_sha256'),(folder/f'view{k}.mol','view_sha256'),(folder/'pocket.pdb','view_pocket_sha256')]:
            assert hashlib.sha256(path.read_bytes()).hexdigest()==r[field],(path,field)
        origin=Chem.MolFromMolFile(str(source),sanitize=False,removeHs=False)
        Chem.SanitizeMol(origin)
        origin=Chem.RemoveHs(origin)
        Chem.SanitizeMol(origin)
        raw_graphs.append(Chem.MolToSmiles(origin,isomericSmiles=False))
        assert raw_graphs[-1]==Chem.MolToSmiles(m,isomericSmiles=False)
        assert np.allclose(origin.GetConformer().GetPositions(),xyz,atol=.00011,rtol=0)
        assert abs(QED.qed(origin)-float(r['qed']))<1e-5
        prot=np.array([[float(line[a:a+8]) for a in (30,38,46)] for line in (folder/'pocket.pdb').read_text().splitlines() if line.startswith(('ATOM','HETATM')) and line[76:78].strip()!='H'])
        distances=np.linalg.norm(xyz[:,None]-prot[None,:],axis=2)
        assert abs(float((distances.min(axis=1)<2.5).mean())-float(r['clash25']))<1e-8
        minpl=float(distances.min())
        errors=[abs(np.linalg.norm(xyz[b.GetBeginAtomIdx()]-xyz[b.GetEndAtomIdx()])-target(b)) for b in m.GetBonds()]
        mae=float(np.mean(errors))
        if j<2 and k in (1,3):
            assert r['protein_residue']==('ALA315' if j==0 else 'ILE384')
        elif j>=2 and k in (2,3):
            a,b,pair,order,ref=[(0,9,'CN',1.,1.47),(2,9,'CO',1.,1.43),(9,7,'CC',1.,1.54),(12,8,'CN',1.,1.47)][j-2]
            assert m.GetAtomWithIdx(a).GetSymbol()+m.GetAtomWithIdx(b).GetSymbol()==pair
            link=m.GetBondBetweenAtoms(a,b)
            assert link is not None and link.GetBondTypeAsDouble()==order and target(link)==ref
            if k==2:
                assert errors[link.GetIdx()]==max(errors)
            if j==2:assert len(errors)==11
            print('Panel',r['panel'],'assigned link',pair,order,format(np.linalg.norm(xyz[a]-xyz[b]),'.3f'))
        assert abs(minpl-float(r['minPL_A']))<0.0001
        assert abs(mae-float(r['bond_MAE_A']))<0.00015
        assert int(minpl>=2.0 and mae<=.10)==int(r['joint'])
        assert distances[int(r['nearest_ligand_atom'])-1,int(r['nearest_protein_atom'])-1]==minpl
        print(r['pdb'],r['condition'],round(minpl,4),round(mae,4),'joint',r['joint'])
    if j in (1,3,4):
        assert raw_graphs[0 if j==1 else 1]==raw_graphs[2]
    print('Distinct decoded graphs',len(graphs))
