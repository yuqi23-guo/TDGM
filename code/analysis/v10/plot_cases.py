"""Figure 3. RDKit connectivity diagrams and orthographic views of archived coordinates."""
from pathlib import Path
import csv,io
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib import patheffects as pe
from matched import evaluate

home=Path(__file__).resolve().parent
src=home/'case_data'
with (src/'cases.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
w,h=514,639
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'Times New Roman','font.size':8.6,'text.color':'#141414'})
fig=plt.figure(figsize=(w/72,h/72))
ax=fig.add_axes((0,0,1,1),xlim=(0,w),ylim=(h,0))
ax.axis('off')
black='#141414'; grey='#555658'; magenta='#8a2589'; good='#006d56'; warn='#a13d19'
white_edge=[pe.Stroke(linewidth=2.2,foreground='white')]
def text(x,y,t,size=8.2,bold=False,ha='left',color=black,sans=False,halo=False):
    style=dict(size=size,va='center',ha=ha,weight='bold' if bold else 'normal',fontname='Arial' if sans else 'Times New Roman')
    if halo:
        ax.text(x,y,t,**style,color='white',zorder=59,path_effects=white_edge)
    return ax.text(x,y,t,**style,color=color,zorder=60)
def path(a,b,color,lw,ls='-',z=2,cap='butt'):
    ax.add_line(Line2D((a[0],b[0]),(a[1],b[1]),lw=lw,color=color,ls=ls,solid_capstyle=cap,zorder=z))
def chem2d(mol,x,y,width,height):
    mol=Chem.Mol(mol)
    rdDepictor.Compute2DCoords(mol,canonOrient=True)
    cw,ch=int(width*9),int(height*9)
    d=rdMolDraw2D.MolDraw2DCairo(cw,ch)
    opt=d.drawOptions()
    opt.bondLineWidth=8.2
    opt.padding=.035
    opt.maxFontSize=65
    opt.minFontSize=40
    opt.clearBackground=False
    d.DrawMolecule(mol)
    d.FinishDrawing()
    img=plt.imread(io.BytesIO(d.GetDrawingText()),format='png')
    ax.imshow(img,extent=(x,x+width,y+height,y),interpolation='none',zorder=4)
def frame(ligs,endpoints):
    xyz=np.vstack(ligs)
    v=np.linalg.svd(xyz-xyz.mean(0),full_matrices=False)[2]
    best=-1e9
    for a in np.linspace(0,2*np.pi,144,endpoint=False):
        for b in (-.4,-.2,0,.2,.4):
            z=np.cos(a)*v[2]+np.sin(a)*v[1]+b*v[0]
            z/=np.linalg.norm(z)
            y=np.cross(z,v[0]); y/=np.linalg.norm(y)
            x=np.cross(y,z)
            M=np.array([x,y,z])
            score=0
            for arr,(l,p) in zip(ligs,endpoints):
                u=arr@M.T
                li=l@M.T; pi=p@M.T
                score+=np.linalg.norm((pi-li)[:2])/np.linalg.norm(p-l)*8
                d2=np.linalg.norm(u[:,None,:2]-u[None,:,:2],axis=-1)
                score-=np.triu(np.maximum(0,.85-d2),1).sum()*.58
                for frac in (.35,.5,.65):
                    q=li*(1-frac)+pi*frac
                    d=np.linalg.norm(u[:,:2]-q[:2],axis=1)
                    score-=np.maximum(0,.86-d)[(np.linalg.norm(arr-l,axis=1)>.1)&(np.linalg.norm(arr-p,axis=1)>.1)].sum()*1.6
            if score>best: best,mat=score,M
    return mat
def molplot(j,code,t,choices):
    folder=src/code
    rs=[r for r in rows if r['folder']==code]
    rec=[rs[k-1] for k in choices]
    mols=[Chem.MolFromMolFile(str(folder/f'view{k}.mol')) for k in choices]
    ligs=[m.GetConformer().GetPositions() for m in mols]
    lines=[l for l in (folder/'pocket.pdb').read_text().splitlines() if l.startswith('ATOM')]
    prot=np.asarray([[float(l[i:i+8]) for i in (30,38,46)] for l in lines])
    res=np.array([f'{l[17:20].strip()}{int(l[22:26])}-{l[21]}' for l in lines])
    elements=[l[76:78].strip() for l in lines]
    near=[(xyz[int(r['nearest_ligand_atom'])-1],prot[int(r['nearest_protein_atom'])-1]) for xyz,r in zip(ligs,rec)]
    for (a,b),r in zip(near,rec):assert abs(np.linalg.norm(a-b)-float(r['minPL_A']))<.0001
    if j>=2:
        i1,i2=[(0,9),(2,9),(9,7),(12,8)][j-2]
        link=['C–N','C–O','C–C','C–N'][j-2]
        for m in mols:
            assert m.GetBondBetweenAtoms(i1,i2).GetBondTypeAsDouble()==1
            assert m.GetAtomWithIdx(i1).GetSymbol()+m.GetAtomWithIdx(i2).GetSymbol()==link[0]+link[2]
        ends=[(xyz[i1],xyz[i2]) for xyz in ligs]
    else:ends=near
    M=frame(ligs,ends)
    residues=[['ALA315-B','TYR363-B','ASP427-B','THR361-B'],
              ['ILE384-A','ASP144-A','ASP385-A'],
              ['LYS216-A','ALA214-A','VAL201-A','LEU264-A'],
              ['LYS216-A','LEU264-A','VAL201-A'],
              ['LYS100-A','VAL82-A','LEU150-A'],
              ['TYR264-A','HIS233-A','GLU303-A','TRP300-A']][j]
    assert set(residues)<=set(res)
    allatoms=np.vstack([*ligs,prot[np.isin(res,residues)]])
    if j in (0,1,2,3,4):
        # Rotate the common camera in the image plane to fit both ligands and nearby residues.
        def fit(angle):
            c,d=np.cos(angle),np.sin(angle)
            trial=np.array([[c,-d,0.],[d,c,0.],[0.,0.,1.]])@M
            ext=np.ptp(allatoms@trial.T,axis=0)
            gain=min(124/ext[0],58/ext[1])*(1-.045*abs(angle))
            return gain,trial
        M=max((fit(angle) for angle in np.linspace(-np.pi/2,np.pi/2,180)),key=lambda pair:pair[0])[1]
    flat=allatoms@M.T
    ctr=(flat.max(0)+flat.min(0))/2
    scale=min(134/np.ptp(flat[:,0]),59/np.ptp(flat[:,1]))
    print(code,scale)
    for k,(xyz,mol,ref) in enumerate(zip(ligs,mols,rec)):
        xc=253+k*174; yc=t+37
        def project(x):
            return (x@M.T-ctr)*np.array([scale,-scale,scale])+[xc,yc,0]
        p=project(prot); q=project(xyz)
        points=[]; labels=[]
        def stick(a,b,ca,cb,thick,depth):
            mid=(a+b)/2
            path(a,mid,ca,thick,z=depth,cap='projecting')
            path(mid,b,cb,thick,z=depth+.001,cap='projecting')
            points.extend([a[:2],mid[:2],b[:2]])
        def color(el,carbon):
            return {'C':carbon,'O':'#db2528','N':'#103e8b','S':'#d2a337','P':'#ca6420'}.get(el,carbon)
        for name in residues:
            ids=np.where(res==name)[0]
            for ii,a in enumerate(ids):
                for b in ids[ii+1:]:
                    length=np.linalg.norm(prot[a]-prot[b])
                    if length>(1.95 if 'S' in [elements[a],elements[b]] else 1.76):continue
                    stick(p[a],p[b],color(elements[a],'#0877cb'),color(elements[b],'#0877cb'),1.58,7+(p[a,2]+p[b,2])*.015)
        carbon=['#cd8a12','#20985b'][k]
        for bond in mol.GetBonds():
            a,b=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()
            stick(q[a],q[b],color(mol.GetAtomWithIdx(a).GetSymbol(),carbon),color(mol.GetAtomWithIdx(b).GetSymbol(),carbon),3.05,15+(q[a,2]+q[b,2])*.015)
        # Each dashed line reports the nearest coordinate pair, without assigning a chemical interaction.
        a,b=project(near[k][0]),project(near[k][1])
        path(a,b,'#696969',1.10,(0,(2.7,1.65)),19)
        a,b=project(ends[k][0]),project(ends[k][1])
        mid=(a[:2]+b[:2])/2
        if j>=2:
            path(a,b,magenta,2.55,z=22)
        else:
            path(a,b,magenta,1.57,(0,(2,1.2)),22)
        points=np.asarray(points)
        def place(anchor,width,height):
            opts=[]
            for x in np.arange(xc-81+width/2,xc+81-width/2,2.5):
                for y in np.arange(yc-35+height/2,yc+35-height/2,2.3):
                    dd=np.abs(points-[x,y])-[width/2,height/2]
                    overlaps=(np.maximum(dd[:,0],dd[:,1])<1.25).sum()
                    conflict=sum(abs(x-u)<(ww+width)/2+1.7 and abs(v-y)<(hh+height)/2+1.6 for u,v,ww,hh in labels)
                    d=float(np.linalg.norm(anchor-[x,y]))
                    penalty=d+overlaps*16+conflict*200
                    opts.append((penalty,x,y))
            _,x,y=min(opts);labels.append((x,y,width,height))
            return x,y
        dist=np.linalg.norm(ends[k][0]-ends[k][1])
        quantity=link if j>=2 else 'minPL'
        dx,dy=[(43,22),(43,-27),(52,-30),(39,28),(42,-30),(5,-30)][j]
        x,y=xc+dx,yc+dy
        tw=57 if j<2 else 52
        labels.append((x,y,tw,10))
        if abs(mid[0]-x)>tw*.55:start=(x+np.sign(mid[0]-x)*tw*.45,y)
        else:start=(x+np.clip(mid[0]-x,-tw*.34,tw*.34),y+np.sign(mid[1]-y)*4.25)
        path(start,mid,'white',2.1,z=24)
        path(start,mid,magenta,.8,z=25)
        ax.add_patch(Circle(mid,1.67,edgecolor='white',facecolor=magenta,linewidth=.54,zorder=26))
        text(x,y,f'{quantity} {dist:.3f} Å',8.55,True,'center',magenta,True,True)
        for name in residues[:2]:
            sub=p[res==name,:2]
            anchor=sub[np.argmax(np.linalg.norm(sub-[xc,yc],axis=1))]
            x,y=place(anchor,len(name)*4.04,7.35)
            if np.linalg.norm([x,y]-anchor)>17:
                path((x,y),anchor,'#6c8191',.45,z=4)
            text(x,y,name,7.35,False,'center','#222d3a',True,True)
        for offset,metric,fld,dtest in [(-40.5,'minPL','minPL_A',True),(41.5,'MAE','bond_MAE_A',False)]:
            v=float(ref[fld])
            ok=(v>=2 if dtest else v<=.1)
            text(xc+offset-6,t+81,f'{metric}  {v:.3f}',8.65,True,'center',good if ok else warn,True)
            ax.text(xc+offset+(29 if dtest else 26),t+81,'✓' if ok else '×',fontname='DejaVu Sans',va='center',ha='center',fontsize=9.25,weight='bold',color=good if ok else warn,zorder=63)
    return rec,mols

def header(y,first):
    if first:
        title,control,treatment='Temporal gating','Uniform with projection','TDGM · late with projection'
    else:
        title,control,treatment='Directional projection','Late without projection','TDGM · late with projection'
    text(2,y+9,title,11.8,True,'left','#172e45')
    text(253,y+9,control,10.35,True,'center','#764d08')
    text(427,y+9,treatment,10.35,True,'center',good)
    path((0,y+18),(514,y+18),'#3d566b',.88)
header(0,True)
header(211,False)
for j,code in enumerate(['4XLI','5W2G','4YHJ','4YHJ_2','3G51','5TJN']):
    t=20+93*j+(25 if j>=2 else 0)
    rec,mols=molplot(j,code,t,[1 if j<2 else 2,3])
    assert ord(rec[0]['panel'])==65+j and all(int(r['valid']) for r in rec)
    text(2,t+9,'('+chr(97+j)+')  '+rec[0]['pdb'],10.6,True)
    text(155,t+9,f"Seed {rec[0]['seed']}  ·  No. {rec[0]['request']}",8.5,False,'right',grey)
    chem2d(mols[1],0,t+16,99,54)
    text(129,t+36,'Joint test',8.45,False,'center','#344852',True)
    assert int(rec[0]['joint'])==0
    text(111,t+49,'Fail',8.8,False,'center',grey,True)
    text(127,t+49,'→',10.5,True,'center',grey,True)
    passed=bool(int(rec[1]['joint']))
    text(144,t+49,'Pass' if passed else 'Fail',9,True,'center',good if passed else warn,True)
    metric,field=('minPL','minPL_A') if j<2 else ('bond MAE','bond_MAE_A')
    delta=float(rec[1][field])-float(rec[0][field])
    text(2,t+81,'Δ '+metric,9.05,True,'left',black,True)
    text(155,t+81,f'{delta:+.3f} Å'.replace('-','−'),9.35,True,'right',good if int(rec[1]['joint']) else black,True)
    path((0,t+91),(514,t+91),'#adbac3',.5)
mats=evaluate()
n=[mats[0][2,4],mats[1][3,4],mats[1][3,3]]
text(1,616,'Matching outcomes per 432 pairs',9.45,True,'left','#172e45')
for x,tag,count in zip([226,343,457],['(a,b)','(c–e)','(f)'],n):
    text(x,616,f'{tag}   {count}',9.5,True,'center','#172e45')
text(1,631,'Joint pass requires minPL ≥ 2.00 Å and bond MAE ≤ 0.10 Å. All distances and errors are in Å.',8.9,False,'left','#344852',True)
dest=home/'manuscript/figures'/'fig3_cases.pdf'
fig.savefig(dest,dpi=600)
plt.close(fig)
