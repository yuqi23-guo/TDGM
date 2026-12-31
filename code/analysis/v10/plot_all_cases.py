"""Assemble the archived PyMOL views and the corresponding evaluation columns."""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

base=Path(__file__).resolve().parent
src=base/'case_data'
with (src/'cases.csv').open(encoding='utf-8') as f:
    rows=list(csv.DictReader(f))
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.linewidth':.5})
w,h=511,637
fig=plt.figure(figsize=(w/72,h/72))
ink='#172e45'
grey='#4a5a70'
teal='#007566'
orange='#ad3d0a'
def text(x,y,t,size=7.5,color=ink,bold=False,align='center'):
    fig.text(x/w,1-y/h,t,ha=align,va='center',fontsize=size,color=color,weight='bold' if bold else 'normal')
def rule(x,y,x2,y2,color='#cad2d7',lw=.55):
    fig.add_artist(Line2D([x/w,x2/w],[1-y/h,1-y2/h],transform=fig.transFigure,color=color,lw=lw))
left=71
col=(w-left)/3
rh=103
for i,s in enumerate(['Uniform with projection','Late without projection','TDGM']):
    x=left+(i+.5)*col
    text(x,7.4,s,9.0,ink,True)
rule(0,16,w-1,16,ink,.90)
for j in range(6):
    block=rows[3*j:3*(j+1)]
    t=17+j*rh
    a=block[0]
    text(2,t+18,a['panel']+'   '+a['pdb'],10.2,ink,True,'left')
    text(2,t+33,'Seed '+a['seed'],8,grey,False,'left')
    text(2,t+46,'Request '+a['request'],8,grey,False,'left')
    text(2,t+72,'minPL',8.0,ink,False,'left')
    text(2,t+83,'Bond MAE',8.0,ink,False,'left')
    text(2,t+94,'Joint test',8.0,ink,True,'left')
    for i,r in enumerate(block):
        xpos=left+i*col
        width=col-16
        ax=fig.add_axes([(xpos+8)/w,1-(t+.75+width/2)/h,width/w,width/2/h])
        ax.imshow(plt.imread(src/r['folder']/f'view{i+1}.png'),interpolation='none')
        ax.axis('off')
        for yi,var,valid in [(72,'minPL_A',float(r['minPL_A'])>=2),(83,'bond_MAE_A',float(r['bond_MAE_A'])<=.10)]:
            s=f"{float(r[var]):.3f} Å"
            text(xpos+col*.51,t+yi,s,8.1,ink,False,'right')
            text(xpos+col*.59,t+yi,'Pass' if valid else 'Fail',8.1,teal if valid else orange,True,'left')
        good=int(r['joint'])==1
        text(xpos+col*.5,t+94,'PASS' if good else 'FAIL',8.5,teal if good else orange,True)
        rule(xpos,t+3,xpos,t+99)
    rule(1,t+102,w-1,t+102,ink if j in (1,5) else '#b9c7d0',.72)
out=base/'supplement/figures'
out.mkdir(parents=True,exist_ok=True)
fig.savefig(out/'figS3_all_cases.pdf',dpi=520)
plt.close(fig)
