"""Render the three archived structures per pocket using a shared orthographic view."""
from pathlib import Path
import csv, sys
import numpy as np
from pymol import cmd
from pymol.cgo import CYLINDER

home=Path(__file__).resolve().parent
with (home/'cases.csv').open(encoding='utf-8') as f: rows=list(csv.DictReader(f))
def basis(pts,contacts):
    # Select one fixed view for a row using ligand spread and nearest-pair visibility.
    pts0=np.vstack(pts)
    X=pts0-pts0.mean(0)
    v=np.linalg.svd(X,full_matrices=False)[2]
    opt=-1e9
    for a in np.linspace(0,2*np.pi,100,endpoint=False):
        for b in (-.35,-.2,0,.2,.35):
            z=np.cos(a)*v[2]+np.sin(a)*v[1]+b*v[0]
            z/=np.linalg.norm(z)
            y=np.cross(z,v[0]); y/=np.linalg.norm(y)
            x=np.cross(y,z)
            M=np.array([x,y,z])
            score=0
            for arr,(l,p) in zip(pts,contacts):
                u=arr@M.T
                li=l@M.T; pi=p@M.T
                clip=(pi-li)[:2]
                score+=np.linalg.norm(clip)/np.linalg.norm(p-l)*5.5
                score+=.14*np.linalg.norm(np.ptp(u[:,:2],axis=0))
                d2=np.linalg.norm(u[:,None,:2]-u[None,:,:2],axis=-1)
                score-=np.triu(np.maximum(0,.86-d2),1).sum()*.65
                for w in (.25,.5,.75,1.0):
                    q=li*(1-w)+pi*w
                    d=np.linalg.norm(u[:,:2]-q[:2],axis=1)
                    score-=np.maximum(0,.68-d)[(u[:,2]>q[2]-.1)&(np.linalg.norm(arr-l,axis=1)>.1)].sum()*1.25
            if score>opt: opt,best=score,M
    viewpoints=np.vstack([pts0]+[p for _,p in contacts])
    view=viewpoints@best.T
    ctr=(view.max(0)+view.min(0))*.5
    center=ctr@best
    h=max(float(np.ptp(view,axis=0)[1])+2.8,(float(np.ptp(view,axis=0)[0])+3.0)/1.85,7.45)
    return best,center,h
def views(pdb,width=880):
    folder=home/pdb
    rs=[r for r in rows if r['folder']==pdb]
    lines=(folder/'pocket.pdb').read_text().splitlines()[:-1]
    prot=np.asarray([[float(x[i:i+8]) for i in (30,38,46)] for x in lines])
    pts=[]
    for k in (1,2,3):
        v=(folder/f'view{k}.mol').read_text().splitlines()
        pts.append(np.array([list(map(float,x.split()[:3])) for x in v[4:4+int(v[3][:3])]]))
    contacts=[(xyz[int(r['nearest_ligand_atom'])-1],prot[int(r['nearest_protein_atom'])-1]) for xyz,r in zip(pts,rs)]
    for (p,q),r in zip(contacts,rs):
        assert abs(np.linalg.norm(p-q)-float(r['minPL_A']))<.0001
    M,c,h=basis(pts,contacts)
    # Transform copies only for the common camera. No atom is moved relative to its neighbours.
    pts0=np.vstack(pts)
    distances=np.linalg.norm(prot[:,None,:]-pts0[None,:,:],axis=-1).min(1)
    ids=[x[21:27] for x in lines]
    near={x for x,d in zip(ids,distances) if d<4.3}
    important={ids[int(r['nearest_protein_atom'])-1] for r in rs}
    print(pdb,important,len(near),round(h,3))
    for j,(r,(l,p)) in enumerate(zip(rs,contacts),1):
        cmd.reinitialize()
        cmd.set('max_threads',2)
        cmd.set('orthoscopic',1)
        cmd.set('ray_opaque_background',1)
        cmd.bg_color('white')
        for key,val in [('ray_shadows',0),('specular',.23),('reflect',.45),('ambient',.61),('shininess',38),('depth_cue',0),('ray_trace_fog',0),('antialias',2),('stick_quality',24),('sphere_quality',2),('valence',0),('ray_trace_mode',0)]:
            cmd.set(key,val)
        cmd.load(str(folder/'pocket.pdb'),'pocket')
        cmd.load(str(folder/f'view{j}.mol'),'lig')
        cmd.hide('everything','all')
        cmd.set_color('aquaCarbon',[.015,.55,.52])
        cmd.set_color('redO',[.91,.20,.18])
        cmd.set_color('blueN',[.16,.36,.83])
        cmd.set_color('greyprot',[.73,.777,.84])
        cmd.set_color('proteinO',[.91,.68,.66])
        cmd.set_color('proteinN',[.66,.75,.92])
        cmd.set_color('nearCarbon',[.40,.48,.59])
        cmd.set_color('strand',[.84,.878,.919])
        cmd.color('greyprot','pocket')
        mask=(prot-c)@M.T
        rear=sorted({int(x[1:5]) for x,d in zip(ids,mask) if d[2]<-1.4})
        if rear: cmd.show('cartoon','pocket and resi '+'+'.join(map(str,rear)))
        cmd.set('cartoon_color','strand','pocket')
        cmd.set('cartoon_transparency',.40,'pocket')
        cmd.set('cartoon_fancy_helices',1)
        # Hide front residues that obscure the centre, keeping the closest residues visible.
        selected=sorted({int(x[1:5]) for x,d in zip(ids,mask) if x in near})
        cmd.select('shell','pocket and resi '+'+'.join(map(str,selected)))
        cmd.select('nearest','pocket and resi '+'+'.join(str(int(x[1:5])) for x in sorted(important)))
        cmd.show('sticks','shell')
        cmd.set('stick_radius',.077,'shell')
        cmd.set('stick_radius',.129,'nearest')
        cmd.color('proteinO','shell and elem O')
        cmd.color('proteinN','shell and elem N')
        cmd.color('nearCarbon','nearest and elem C')
        cmd.color('redO','nearest and elem O')
        cmd.color('blueN','nearest and elem N')
        cmd.color('aquaCarbon','lig')
        cmd.color('redO','lig and elem O')
        cmd.color('blueN','lig and elem N')
        cmd.show('sticks','lig')
        cmd.set('stick_radius',.166,'lig')
        cmd.show('spheres','lig')
        cmd.set('sphere_scale',.19,'lig')
        cmd.set('sphere_scale',.205,'lig and elem O')
        cmd.set('stick_transparency',.41,'shell and not nearest')
        dash=[]
        for t in np.linspace(.18,.89,5):
            p1=l+(p-l)*t
            p2=l+(p-l)*(t+.085)
            dash += [CYLINDER,*p1,*p2,.08,.91,.46,.025,.91,.46,.025]
        cmd.load_cgo(dash,'distance_marker')
        cmd.viewport(width,width//2)
        cmd.set_view([*M.T.ravel().tolist(),0.,0.,-h/(2*np.tan(np.deg2rad(10))),*c.tolist(),h/(2*np.tan(np.deg2rad(10)))-8,h/(2*np.tan(np.deg2rad(10)))+9,20.0])
        cmd.png(str(folder/f'view{j}.png'),width=width,height=width//2,ray=1,quiet=1)
if __name__=='__main__':
    for code in sys.argv[1:] or list(dict.fromkeys(r['folder'] for r in rows)):views(code)
