from pathlib import Path
import math, re, subprocess, shutil, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from rdkit.Chem.Draw import rdMolDraw2D

ROOT = Path('/root/autodl-tmp/PMDM')
OUT = ROOT / 'experiments/case_docking_more_candidates_20260715'
OUT.mkdir(parents=True, exist_ok=True)
VINA = '/root/miniconda3/envs/mol/bin/vina'
MPL = '/root/miniconda3/envs/mol/bin/mk_prepare_ligand.py'
MKE = '/root/miniconda3/envs/mol/bin/mk_export.py'
OBABEL = '/root/miniconda3/envs/mol/bin/obabel'

CASES = [
    ('c0012_4dhm','c001_0','experiments/opt_plclash_lategeom_valid100_best10_20260705/plclash_lategeom_v1/c0012_4dhm/generate_ref/c001_0.sdf'),
    ('c0066_5ewz','c006_5','experiments/opt_plclash_lategeom_valid100_best10_20260705/plclash_lategeom_v1/c0066_5ewz/generate_ref/c006_5.sdf'),
    ('c0091_3vri','c009_0','experiments/opt_plclash_lategeom_valid100_best10_20260705/plclash_lategeom_v1/c0091_3vri/generate_ref/c009_0.sdf'),
    ('c0019_4dho','c001_2','experiments/opt_plclash_lategeom_valid100_best10_20260705/plclash_lategeom_v1/c0019_4dho/generate_ref/c001_2.sdf'),
    ('c0095_3vrj','c009_1','experiments/opt_plclash_lategeom_valid100_best10_20260705/plclash_lategeom_v1/c0095_3vrj/generate_ref/c009_1.sdf'),
    ('c0093_3vrj','c009_9','experiments/opt_plclash_lategeom_valid100_best10_20260705/plclash_lategeom_v1/c0093_3vrj/generate_ref/c009_9.sdf'),
    ('c0050_5ok9','c005_9','experiments/opt_plclash_lategeom_valid100_best10_20260705/plclash_lategeom_v1/c0050_5ok9/generate_ref/c005_9.sdf'),
    ('c0044_5oeh','c004_2','experiments/opt_plclash_lategeom_valid100_best10_20260705/plclash_lategeom_v1/c0044_5oeh/generate_ref/c004_2.sdf'),
    ('c0020_4dho','c002_1','experiments/opt_plclash_lategeom_valid100_best10_20260705/plclash_lategeom_v1/c0020_4dho/generate_ref/c002_1.sdf'),
    ('c0058_4bg6','c005_7','experiments/opt_plclash_lategeom_valid100_best10_20260705/plclash_lategeom_v1/c0058_4bg6/generate_ref/c005_7.sdf'),
    ('c0083_3upr','c008_8','experiments/opt_plclash_lategeom_valid100_best10_20260705/plclash_lategeom_v1/c0083_3upr/generate_ref/c008_8.sdf'),
    ('c0045_5ok9','c004_9','experiments/opt_plclash_lategeom_valid100_best10_20260705/plclash_lategeom_v1/c0045_5ok9/generate_ref/c004_9.sdf'),
]

HYDROPHOBIC_RES = {'ALA','VAL','LEU','ILE','MET','PHE','TRP','TYR','PRO','CYS'}
COLORS = {'C':'#4B5563','N':'#0072B2','O':'#D55E00','S':'#CC79A7','P':'#AA4499','F':'#009E73','CL':'#009E73','BR':'#009E73','I':'#009E73'}


def run(cmd, cwd=None, timeout=300):
    cp = subprocess.run(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    if cp.returncode != 0:
        raise RuntimeError('command failed: ' + ' '.join(map(str, cmd)) + '\n' + cp.stdout[-2000:])
    return cp.stdout


def mol_from_sdf(path):
    suppl = Chem.SDMolSupplier(str(path), sanitize=True, removeHs=False)
    mols = [m for m in suppl if m is not None]
    if not mols:
        raise ValueError(f'no mol in {path}')
    return mols[0]


def center_from_mol(mol):
    conf = mol.GetConformer()
    pts = np.array([conf.GetAtomPosition(i) for i in range(mol.GetNumAtoms())], dtype=float)
    return pts.mean(axis=0)


def parse_vina_score(text):
    for line in text.splitlines():
        if re.match(r'^\s*1\s+', line):
            parts = line.split()
            if len(parts) >= 2:
                return float(parts[1])
    m = re.search(r'Estimated Free Energy of Binding\s*:\s*([-+]?\d+(?:\.\d+)?)', text)
    return float(m.group(1)) if m else float('nan')


def pdb_atom_records(pdb_path):
    atoms = []
    with open(pdb_path, 'r', errors='ignore') as f:
        for line in f:
            if not (line.startswith('ATOM') or line.startswith('HETATM')):
                continue
            try:
                name = line[12:16].strip()
                resn = line[17:20].strip()
                chain = line[21].strip() or 'A'
                resi = line[22:26].strip()
                x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
                elem = line[76:78].strip().upper()
                if not elem:
                    elem = ''.join([c for c in name if c.isalpha()])[:2].upper()
                    if len(elem) == 2 and elem[1].islower(): elem = elem.capitalize()
                    elem = elem[:1] if elem[:1] in list('CNOSPH') else elem
                atoms.append({'name':name,'resn':resn,'chain':chain,'resi':resi,'coord':np.array([x,y,z]),'element':elem.upper(),'line':line.rstrip('\n')})
            except Exception:
                continue
    return atoms


def ligand_atom_records(mol):
    conf = mol.GetConformer()
    rows = []
    for atom in mol.GetAtoms():
        i = atom.GetIdx()
        p = conf.GetAtomPosition(i)
        rows.append({'idx':i,'element':atom.GetSymbol().upper(),'coord':np.array([p.x,p.y,p.z]),'charge':atom.GetFormalCharge(),
                     'aromatic': atom.GetIsAromatic()})
    return rows


def dist(a,b):
    return float(np.linalg.norm(a-b))


def detect_interactions(pocket_pdb, lig_sdf):
    prot = pdb_atom_records(pocket_pdb)
    mol = mol_from_sdf(lig_sdf)
    lig = ligand_atom_records(mol)
    interactions = []
    for la in lig:
        for pa in prot:
            d = dist(la['coord'], pa['coord'])
            if d > 4.2:
                continue
            residue = f"{pa['resn']}{pa['resi']}{pa['chain']}"
            if d <= 3.5 and la['element'] in {'N','O','S'} and pa['element'] in {'N','O','S'}:
                interactions.append({'type':'H-bond/proximal polar','lig_atom':la['idx'],'lig_element':la['element'], 'residue':residue, 'protein_atom':pa['name'], 'distance':d})
            if d <= 4.0 and la['element'] == 'C' and pa['element'] == 'C' and pa['resn'] in HYDROPHOBIC_RES:
                interactions.append({'type':'Hydrophobic contact','lig_atom':la['idx'],'lig_element':la['element'], 'residue':residue, 'protein_atom':pa['name'], 'distance':d})
            if d <= 4.0 and ((la['charge'] > 0 and pa['resn'] in {'ASP','GLU'} and pa['element'] == 'O') or (la['charge'] < 0 and pa['resn'] in {'LYS','ARG','HIS'} and pa['element'] == 'N')):
                interactions.append({'type':'Salt-bridge candidate','lig_atom':la['idx'],'lig_element':la['element'], 'residue':residue, 'protein_atom':pa['name'], 'distance':d})
    # keep shortest per type/residue/lig atom to avoid noisy duplicates
    best = {}
    for it in interactions:
        key = (it['type'], it['residue'], it['lig_atom'])
        if key not in best or it['distance'] < best[key]['distance']:
            best[key] = it
    rows = sorted(best.values(), key=lambda x: (x['type'], x['distance']))
    return mol, rows, prot, lig


def write_ligand_pdb_from_sdf(sdf, out_pdb, resn='LIG'):
    run([OBABEL, str(sdf), '-O', str(out_pdb), '--title', resn], timeout=60)
    # normalize ligand records to HETATM and residue name LIG
    lines = []
    serial = 1
    for line in open(out_pdb, errors='ignore'):
        if line.startswith(('ATOM','HETATM')):
            name = line[12:16]
            x = line[30:38]; y=line[38:46]; z=line[46:54]
            elem = line[76:78].strip() or ''.join([c for c in name if c.isalpha()])[:1]
            lines.append(f"HETATM{serial:5d} {name:<4s} {resn:>3s} X   1    {x}{y}{z}  1.00 20.00          {elem:>2s}\n")
            serial += 1
    lines.append('END\n')
    out_pdb.write_text(''.join(lines))


def merge_complex(pocket_pdb, ligand_pdb, out_pdb):
    lines = []
    for line in open(pocket_pdb, errors='ignore'):
        if line.startswith(('ATOM','HETATM')):
            lines.append(line.rstrip('\n') + '\n')
    lines.append('TER\n')
    for line in open(ligand_pdb, errors='ignore'):
        if line.startswith('HETATM'):
            lines.append(line.rstrip('\n') + '\n')
    lines.append('END\n')
    out_pdb.write_text(''.join(lines))


def draw_ligand_interactions(case_dir, case_id, lig_sdf, interactions):
    mol = Chem.RemoveHs(mol_from_sdf(lig_sdf), sanitize=True)
    AllChem.Compute2DCoords(mol)
    atom_colors = {}
    highlight_atoms = set()
    for it in interactions:
        idx = int(it['lig_atom'])
        if idx < mol.GetNumAtoms():
            highlight_atoms.add(idx)
            atom_colors[idx] = (0.0, 0.45, 0.70) if 'H-bond' in it['type'] else (0.85, 0.37, 0.0)
    drawer = rdMolDraw2D.MolDraw2DSVG(720, 520)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.bondLineWidth = 2
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol, highlightAtoms=list(highlight_atoms), highlightAtomColors=atom_colors)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    (case_dir / f'{case_id}_ligand2d.svg').write_text(svg)

    # interaction schematic
    top = interactions[:12]
    fig, ax = plt.subplots(figsize=(5.4, 3.5), dpi=220)
    ax.axis('off')
    ax.text(0.5, 0.52, 'Ligand', ha='center', va='center', fontsize=11, weight='bold', color='#17212B',
            bbox=dict(boxstyle='round,pad=0.35', fc='#F4F7FA', ec='#CBD5E1', lw=0.8))
    if not top:
        ax.text(0.5, 0.25, 'No contacts under current cutoffs', ha='center', va='center', fontsize=8, color='#637083')
    for i, it in enumerate(top):
        ang = 2 * math.pi * i / max(1, len(top)) + math.pi / 8
        x = 0.5 + 0.39 * math.cos(ang); y = 0.52 + 0.32 * math.sin(ang)
        color = '#0072B2' if 'H-bond' in it['type'] else ('#D55E00' if 'Hydrophobic' in it['type'] else '#009E73')
        ax.plot([0.5, x], [0.52, y], color=color, lw=1.25, alpha=0.85, linestyle='--' if 'H-bond' in it['type'] else '-')
        label = f"{it['residue']}\n{it['type'].split()[0]} {it['distance']:.1f} Å"
        ax.text(x, y, label, ha='center', va='center', fontsize=6.5, color='#17212B',
                bbox=dict(boxstyle='round,pad=0.22', fc='white', ec=color, lw=0.8))
    ax.set_title(case_id, fontsize=10, color='#17212B', weight='bold')
    fig.savefig(case_dir / f'{case_id}_interaction_map.png', bbox_inches='tight')
    fig.savefig(case_dir / f'{case_id}_interaction_map.svg', bbox_inches='tight')
    plt.close(fig)


def draw_pose3d(case_dir, case_id, pocket_pdb, lig_sdf, interactions):
    mol, rows, prot, lig = detect_interactions(pocket_pdb, lig_sdf)
    lig_coords = np.array([a['coord'] for a in lig])
    center = lig_coords.mean(axis=0)
    near = [a for a in prot if dist(a['coord'], center) < 8.0]
    fig = plt.figure(figsize=(5.2, 4.2), dpi=240)
    ax = fig.add_subplot(111, projection='3d')
    if near:
        coords = np.array([a['coord'] for a in near])
        ax.scatter(coords[:,0], coords[:,1], coords[:,2], s=8, c='#C8D1DA', alpha=0.28, depthshade=False)
    # ligand bonds
    conf = mol.GetConformer()
    segs=[]; cols=[]
    for b in mol.GetBonds():
        a1=b.GetBeginAtomIdx(); a2=b.GetEndAtomIdx()
        p1=np.array(conf.GetAtomPosition(a1)); p2=np.array(conf.GetAtomPosition(a2))
        segs.append([p1,p2]); cols.append('#26323F')
    if segs:
        ax.add_collection3d(Line3DCollection(segs, colors=cols, linewidths=2.4))
    for a in lig:
        c = COLORS.get(a['element'].upper(), '#4B5563')
        ax.scatter([a['coord'][0]],[a['coord'][1]],[a['coord'][2]], s=38, c=c, edgecolors='white', linewidths=0.4, depthshade=False)
    # draw top interactions
    for it in rows[:10]:
        la = next((x for x in lig if x['idx']==it['lig_atom']), None)
        pa = next((x for x in prot if f"{x['resn']}{x['resi']}{x['chain']}"==it['residue'] and x['name']==it['protein_atom']), None)
        if la is None or pa is None: continue
        color = '#0072B2' if 'H-bond' in it['type'] else ('#D55E00' if 'Hydrophobic' in it['type'] else '#009E73')
        ax.plot([la['coord'][0],pa['coord'][0]],[la['coord'][1],pa['coord'][1]],[la['coord'][2],pa['coord'][2]], color=color, lw=1.4, linestyle='--', alpha=0.9)
        ax.text(pa['coord'][0],pa['coord'][1],pa['coord'][2], it['residue'], fontsize=5.2, color='#17212B')
    ax.set_title(case_id, fontsize=9, weight='bold', color='#17212B')
    ax.set_axis_off()
    lim = 7.5
    ax.set_xlim(center[0]-lim, center[0]+lim); ax.set_ylim(center[1]-lim, center[1]+lim); ax.set_zlim(center[2]-lim, center[2]+lim)
    ax.view_init(elev=22, azim=35)
    fig.savefig(case_dir / f'{case_id}_pose3d.png', bbox_inches='tight', pad_inches=0.02)
    fig.savefig(case_dir / f'{case_id}_pose3d.svg', bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    return rows


def process_case(pocket, ligand, rel_sdf):
    case_id = f'{pocket}_{ligand}'
    case_dir = OUT / case_id
    case_dir.mkdir(exist_ok=True)
    src_sdf = ROOT / rel_sdf
    pocket_pdb = ROOT / f'data/crossdock_valid100_pockets_20260704/pockets/{pocket}_pocket10.pdb'
    receptor = ROOT / f'data/crossdock_valid100_pockets_20260704/receptors_pdbqt/{pocket}_receptor.pdbqt'
    ligand_sdf = case_dir / f'{case_id}_input.sdf'
    shutil.copy2(src_sdf, ligand_sdf)
    shutil.copy2(pocket_pdb, case_dir / f'{case_id}_pocket10.pdb')
    shutil.copy2(receptor, case_dir / f'{case_id}_receptor.pdbqt')

    mol = mol_from_sdf(ligand_sdf)
    cen = center_from_mol(mol)
    lig_pdbqt = case_dir / f'{case_id}_ligand.pdbqt'
    docked_pdbqt = case_dir / f'{case_id}_vina_docked.pdbqt'
    docked_sdf = case_dir / f'{case_id}_vina_docked.sdf'
    docked_pdb = case_dir / f'{case_id}_vina_docked_ligand.pdb'
    complex_pdb = case_dir / f'{case_id}_complex.pdb'
    log = case_dir / f'{case_id}_vina.log'

    try:
        run([MPL, '-i', str(ligand_sdf), '-o', str(lig_pdbqt)], timeout=60)
        prep_method = 'Meeko mk_prepare_ligand'
    except Exception:
        run([OBABEL, str(ligand_sdf), '-O', str(lig_pdbqt)], timeout=60)
        prep_method = 'OpenBabel SDF-to-PDBQT fallback'
    out = run([VINA, '--receptor', str(receptor), '--ligand', str(lig_pdbqt),
               '--center_x', f'{cen[0]:.4f}', '--center_y', f'{cen[1]:.4f}', '--center_z', f'{cen[2]:.4f}',
               '--size_x', '22', '--size_y', '22', '--size_z', '22', '--exhaustiveness', '32', '--num_modes', '9',
               '--out', str(docked_pdbqt), '--cpu', '4'], timeout=600)
    log.write_text(out)
    score = parse_vina_score(out)
    try:
        run([MKE, str(docked_pdbqt), '-s', str(docked_sdf)], timeout=60)
    except Exception:
        run([OBABEL, str(docked_pdbqt), '-O', str(docked_sdf)], timeout=60)
    write_ligand_pdb_from_sdf(docked_sdf, docked_pdb)
    merge_complex(pocket_pdb, docked_pdb, complex_pdb)
    rows = draw_pose3d(case_dir, case_id, pocket_pdb, docked_sdf, [])
    mol2, interactions, prot, lig = detect_interactions(pocket_pdb, docked_sdf)
    pd.DataFrame(interactions).to_csv(case_dir / f'{case_id}_interactions.csv', index=False)
    draw_ligand_interactions(case_dir, case_id, docked_sdf, interactions)
    # redraw pose with interactions after detection
    draw_pose3d(case_dir, case_id, pocket_pdb, docked_sdf, interactions)
    return {'case_id':case_id,'pocket':pocket,'ligand':ligand,'input_sdf':str(src_sdf),'docked_score':score,
            'dock_center_x':cen[0],'dock_center_y':cen[1],'dock_center_z':cen[2],
            'n_interactions':len(interactions),'n_hbond':sum('H-bond' in x['type'] for x in interactions),
            'n_hydrophobic':sum('Hydrophobic' in x['type'] for x in interactions),
            'complex_pdb':str(complex_pdb),'docked_sdf':str(docked_sdf),'ligand_prep_method':prep_method}

summary=[]
for c in CASES:
    print('PROCESS', c[0], c[1], flush=True)
    try:
        summary.append(process_case(*c))
    except Exception as e:
        summary.append({'case_id':f'{c[0]}_{c[1]}','pocket':c[0],'ligand':c[1],'error':repr(e)})
        print('ERROR', c, repr(e), flush=True)

pd.DataFrame(summary).to_csv(OUT / 'case_docking_summary.csv', index=False)
(OUT / 'case_docking_summary.json').write_text(json.dumps(summary, indent=2))
print('DONE', OUT)
