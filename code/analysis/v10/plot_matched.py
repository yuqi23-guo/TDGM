"""Supplementary Figure S4. All counts use matching by pocket, seed and request."""
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matched import BASE, read, evaluate, U, UP, L, T, key, case_d

mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.2,'pdf.fonttype':42})
ink='#152f47'
gray='#4c6074'
passcol='#006b58'
fail='#a73b14'
rows=read('case_data/cases.csv')
records={(key(r),r['condition']):r for r in read('data/matched_requests.csv')}
w,h=511,629
fig=plt.figure(figsize=(w/72,h/72))
def label(x,y,t,sz=8.3,align='left',bold=False,col=ink):
    fig.text(x/w,1-y/h,t,fontsize=sz,ha=align,va='center',color=col,weight='bold' if bold else 'normal')
def box(x,y,dx,dy,c):
    fig.add_artist(Rectangle((x/w,1-(y+dy)/h),dx/w,dy/h,transform=fig.transFigure,fc=c,ec='none',zorder=-1))
label(1,8,'A    Outcomes at the same request index',11.3,bold=True)
label(1,25,'Each matrix covers 432 requests. Rows give the starting condition and columns the comparison.',8.65,col=gray)
codes=['Inv','None','B','D','Both']
for n,(m,title,subtitle) in enumerate(zip(evaluate(),['Timing with projection','Late guidance','Uniform guidance'],['Uniform → late','Without → with projection','Without → with projection'])):
    left=n*174
    mid=left+81
    label(mid,47,title,8.75,'center',True)
    label(mid,61,subtitle,8.2,'center',False,gray)
    for i,name in enumerate(codes):
        label(left+27+(i+.5)*26.5,80,name,8.1,'center',True)
        label(left+23,89+(i+.5)*18.6,name,8.1,'right',True)
    for (i,j),v in np.ndenumerate(m):
        x=left+27+j*26.5
        y=89+i*18.6
        gain=(j==4 and i<4)
        loss=(i==4 and j<4)
        bg=('#d9f1e9' if gain else '#fbe6da' if loss else '#dae5ee' if i==j else '#f2f5f8')
        box(x,y,25.35,17.55,bg)
        label(x+12.68,y+8.78,str(v),9.25,'center',v>0 and (gain or loss),('#75818a' if v==0 else passcol if gain else fail if loss else ink))
    g,l=m[:-1,4].sum(),m[4,:-1].sum()
    for dx,v,t,c in [(-53,g,'Gain',passcol),(0,l,'Loss',fail),(53,format(g-l,'+d').replace('-','−'),'Net',ink)]:
        label(mid+dx,194,f'{t} {v}',8.55,'center',True,c)
label(0,213,'Inv = invalid.  None = neither criterion.  B = bond only.  D = distance only.  Both = jointly feasible.',8.5,col=gray)
box(0,226,511,.7,'#aec1cf')
label(1,242,'B    Where the six examples fall relative to each cutoff',11.3,bold=True)
markers=[('D','#8f5b9d',U),('s','#566782',UP),('^','#ba571c',L),('o','#006f5c',T)]
handles=[Line2D([],[],ls='',marker=m,ms=6.4,mfc=c,mec='white',mew=.45,label='Uniform without projection' if name==U else name) for m,c,name in markers]
fig.legend(handles=handles,loc='center',bbox_to_anchor=(.50,1-262/h),ncol=4,frameon=False,fontsize=8.15,columnspacing=1.05,handletextpad=.2,handlelength=1.3)
for k,(field,title,lo,hi,threshold,ticks) in enumerate([('minPL_A','Minimum distance (Å)',1.76,2.86,2,[1.8,2,2.2,2.4,2.6,2.8]),('bond_MAE_A','Bond MAE (Å)',0,.26,.1,[0,.05,.1,.15,.2,.25])]):
    ax=fig.add_axes([(63+k*236)/w,121/h,201/w,201/h])
    ax.set_xlim(lo,hi)
    ax.set_ylim(5.5,-.5)
    ax.axvspan(*( (lo,threshold) if k else (threshold,hi) ),fc='#e6f5ef')
    ax.axvline(threshold,color=passcol,lw=1.05,ls='--')
    ax.set_title(title,fontsize=9.6,weight='bold',color=ink,pad=18)
    ax.text((threshold+hi)/2 if k==0 else (lo+threshold)/2,-.76,'Pass  ≥ 2.00' if k==0 else 'Pass  ≤ 0.10',ha='center',va='center',fontsize=8.05,color=passcol)
    ax.set_yticks(range(6),[r['panel']+'  '+r['pdb']+(' #'+r['request'] if r['pdb']=='4YHJ' else '') for r in rows[::3]] if not k else [])
    ax.set_xticks(ticks,[format(t,'.2f' if k else '.1f') for t in ticks])
    ax.tick_params(axis='y',labelsize=7.65)
    ax.tick_params(length=0,labelcolor=ink,pad=5)
    for border in ax.spines.values():border.set_visible(False)
    for j in range(7):ax.axhline(j-.5,color='#bdcbd3',lw=.6)
    for j in range(6):
        for i,(sym,color,cond) in enumerate(markers):
            r=records[key(rows[3*j]),cond]
            assert r['condition']==cond
            x=float(r[field])
            assert lo<x<hi
            ax.plot(x,j+(i-1.5)*.221,marker=sym,ms=6.15,ls='',mfc=color,mec='white',mew=.6,zorder=5)
# C reports the same matched request as the late pair in Figure 3d.
# The reported projection difference is calculated before rounding.
def case_grid(top):
    label(1,top+9,'C    Timing and projection in 4YHJ',11.3,bold=True)
    label(510,top+9,'Case D   ·   Seed 2022   ·   Request 4',8.7,'right',True,gray)
    y=top+21
    columns=((91,147,205),(275,331,395))
    box(0,y,w,26,'#eaf1f6')
    box(0,y+41,w,15,'#f2f6fa')
    box(244,y+41,187,15,passcol)
    for i,title in enumerate(('Without projection','With projection')):
        label([153,337.5][i],y+6.7,title,9.15,'center',True)
        for x,name in zip(columns[i],['minPL','Bond MAE','Joint']):
            label(x,y+19.3,name,8.15,'center',True)
    label(5,y+13,'Timing',8.8,'left',True)
    label(471,y+13,'Δ bond MAE',8.3,'center',True)
    for x in [62,244,431]:
        box(x,y,.62,56,'#c0d2dd')
    for v in [0,26,56]:
        box(0,y+v,w,.55,'#90aabb')
    for i,(name,raw,proj,change) in enumerate(case_d()):
        mid=y+33.6+15*i
        label(5,mid,name,8.55,'left',True)
        for col,r in enumerate((raw,proj)):
            passed=bool(int(r['joint']))
            x1,x2,x3=columns[col]
            value='white' if passed else ink
            verdict='white' if passed else fail
            label(x1,mid,f"{float(r['minPL_A']):.3f}",8.65,'center',passed,value)
            label(x2,mid,f"{float(r['bond_MAE_A']):.3f}",8.65,'center',True,verdict)
            label(x3,mid,'Pass (TDGM)' if passed else 'Fail',8.4,'center',True,verdict)
        label(471,mid,f"{change:+.3f}".replace('-','−'),8.85,'center',True,passcol if i else ink)
    label(1,y+66,'Distances and errors in Å.  Δ bond MAE = with projection − without projection at each timing.',8.4,col=gray)
box(0,531,511,.7,'#aec1cf')
case_grid(534)
out=BASE/'supplement/figures/figS4_matched.pdf'
fig.savefig(out,dpi=500)
plt.close(fig)
