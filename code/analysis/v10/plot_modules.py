"""Schedule-by-projection contrasts and telemetry from the archived 24-group experiment."""
from pathlib import Path
import numpy as np
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
home=Path(__file__).resolve().parent
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.55,'xtick.labelsize':7.6,'ytick.labelsize':7.3,'xtick.major.width':.5,'ytick.major.width':.5})
def read(kind):
    with (home/'data'/f'{kind}_group_metrics_20261208.csv').open(encoding='utf-8-sig') as f:
        return sorted(csv.DictReader(f),key=lambda r:r['pocket'])
arms=['T7_uniform_raw','T1_eq','T6_late_raw','T4_late']
idx=np.random.default_rng(20261215).integers(0,24,(10000,24))
blue,red,ink='#006da6','#b6480b','#192e44'
def chart(kind,specs,dest):
    panel=read(kind)
    fig,axes=plt.subplots(1,3,figsize=(7.08,2.35))
    fig.subplots_adjust(left=.068,bottom=.253,right=.99,top=.795,wspace=.39)
    for j,(ax,(field,title,scale,ylim,ticks,display,note)) in enumerate(zip(axes,specs)):
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#dae2e8',lw=.5)
        ax.set_xlim(-.63,1.60)
        ax.set_ylim(ylim)
        ax.set_yticks(ticks)
        ax.set_xticks([0,1],['Uniform','Late'])
        ax.tick_params(length=2.0,colors=ink)
        ax.spines['bottom'].set_color('#667887')
        ax.spines['left'].set_color('#667887')
        ax.set_title(chr(65+j)+'   '+title,fontsize=8.85,loc='left',pad=7,color=ink,weight='bold',x=-.135)
        ax.text(.5,-.32,note,fontsize=7.2,ha='center',va='center',weight='bold',color=ink,transform=ax.transAxes)
        if ylim[0]<0:ax.axhline(y=0,color='#83919d',lw=.7)
        for k,(color,marker,style,dx) in enumerate([(red,'s','--',-.0475),(blue,'o','-',.0475)]):
            y=[];ci=[]
            for arm in arms[k::2]:
                v=np.array([float(r[field]) for r in panel if r['arm']==arm])*scale
                assert v.size==24
                y.append(v.mean())
                ci.append(np.quantile(v[idx].mean(1),[.025,.975]))
            lo,hi=np.array(ci).T
            assert np.min(lo)>ylim[0] and np.max(hi)<ylim[1]
            x=np.array([0,1])+dx
            ax.plot(x,y,linestyle=style,color=color,lw=1.3,marker=marker,ms=4.4,zorder=4)
            ax.errorbar(x,y,yerr=[y-lo,hi-y],color=color,fmt='none',capsize=2.3,lw=.82,zorder=3)
            for pos,yy in enumerate(y):
                ax.annotate(display.format(yy).replace('-','−'),xy=(x[pos],yy),ha='right' if k==0 else 'left',va='center',fontsize=7.0,weight='bold',color=color,xytext=(-5 if k==0 else (-12 if field=="dose_retention" and pos==0 else 5), (9 if y[1]>=y[0]-1e-6 else -9) if k==0 and pos==1 else (-16 if field=='dose_retention' else (-9 if y[1]>=y[0] else 9)) if k==1 and pos==0 else 0),textcoords='offset points',bbox=dict(fc='white',ec='none',pad=.5,alpha=.9))
    fig.legend([Line2D([],[],color=red,marker='s',linestyle='--',ms=4,lw=1.25),Line2D([],[],color=blue,marker='o',linestyle='-',ms=4,lw=1.25)],['Without projection','With projection'],loc='upper center',bbox_to_anchor=(.5,1.01),ncol=2,frameon=False,fontsize=7.9,handlelength=2.1)
    dest.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest,dpi=400)
    plt.close(fig)
chart('factorial',[
    ('steric','Steric yield (%)',100,(17,58),[20,30,40,50],'{:.1f}','Schedule effect  +7.2 pp'),
    ('joint','Joint-feasible yield (%)',100,(10,46),[10,20,30,40],'{:.1f}','Interaction  +9.3 pp'),
    ('bond','Bond MAE (Å)',1,(.10,.215),[.10,.13,.16,.19],'{:.3f}','Late projection effect  −0.024 Å')
],home/'manuscript/figures/fig2_factorial.pdf')
chart('telemetry',[
    ('conflict_rate','Conflicting steps (%)',100,(38,78),[40,50,60,70],'{:.1f}','Active steps only'),
    ('safe_cosine','Post-filter cosine',1,(-.175,.137),[-.15,-.10,-.05,0,.05,.10],'{:.3f}','Before late projection  −0.148'),
    ('dose_retention','Norm retained (%)',100,(93,102),[94,96,98,100],'{:.1f}','Nominal dose  1.500')
],home/'supplement/figures/figS2_telemetry.pdf')
