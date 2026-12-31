import json,pathlib
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
DEV=pathlib.Path('/root/autodl-tmp/tdgm_schedule_compare_20260917/results/summary')
CON=pathlib.Path('/root/autodl-tmp/tdgm_schedule_confirm_20260917/results/summary')
PRO=pathlib.Path('/root/autodl-tmp/tdgm_clean_profile_20260918')
dev=json.load(open(DEV/'efficiency_contact_summary.json'));con=json.load(open(CON/'efficiency_contact_summary.json'));prof=json.load(open(PRO/'clean_profile_report.json'))
# Endpoint values from existing summaries.
ds=json.load(open('/root/autodl-tmp/tdgm_schedule_compare_20260917/results/summary/summary.json'))
cs=json.load(open('/root/autodl-tmp/tdgm_schedule_confirm_20260917/results/summary/summary.json'))
def armmap(x):return {r['arm']:r for r in x['arm_summary']}
dm,cm=armmap(ds),armmap(cs)
fig,ax=plt.subplots(2,2,figsize=(10.8,8.2));blue='#315c8c';orange='#d0812b';gray='#777777'
# A: benefit versus path
for j,(name,x) in enumerate([('Development (20 pockets)',dev),('Independent confirmation (50 pockets)',con)]):
 for arm,color,label in [('uniform',orange,'Uniform equal budget'),('window',blue,'Window 50–80%')]:
  q=x['efficiency'][arm];ax[0,0].scatter(q['mean_path'],q['mean_benefit'],s=70,color=color,label=label if j==0 else None,marker='o' if j==0 else 's')
  ax[0,0].annotate('Dev' if j==0 else 'Confirm',(q['mean_path'],q['mean_benefit']),xytext=(4,4),textcoords='offset points',fontsize=8)
ax[0,0].set_xlabel('Realized correction path');ax[0,0].set_ylabel('Clash-energy reduction vs prior');ax[0,0].set_title('A  Benefit for applied correction');ax[0,0].legend(frameon=False,fontsize=8)
# B: efficiency ratios with bootstrap CI
ys=[];lo=[];hi=[];labs=[]
for name,x in [('Dev',dev),('Confirm',con)]:
 for metric,short in [('per_path','per path'),('per_active_step','per active step')]:
  z=x['efficiency']['bootstrap_comparison'][metric];ys.append(z['point_ratio_window_over_uniform']);lo.append(z['ratio_ci_low']);hi.append(z['ratio_ci_high']);labs.append(name+'\n'+short)
xx=np.arange(4);ax[0,1].errorbar(xx,ys,yerr=[np.array(ys)-lo,np.array(hi)-ys],fmt='o',capsize=4,color=blue);ax[0,1].axhline(1,color='black',lw=.8);ax[0,1].set_xticks(xx,labs);ax[0,1].set_ylabel('Window / uniform efficiency ratio');ax[0,1].set_title('B  Cluster-bootstrap efficiency gain')
# C: clean runtime
pm={r['arm']:r for r in prof['summary']};arms=['prior_only','uniform_budget30','uniform_peak','window_50_80'];labels=['Prior','Uniform\nequal budget','Uniform\nstrong','Window\n50–80%'];vals=[pm[a]['mean_seconds'] for a in arms];q1=[pm[a]['q25_seconds'] for a in arms];q3=[pm[a]['q75_seconds'] for a in arms]
ax[1,0].bar(range(4),vals,color=[gray,orange,'#b5443c',blue]);ax[1,0].errorbar(range(4),vals,yerr=[np.array(vals)-q1,np.array(q3)-vals],fmt='none',ecolor='black',capsize=3);ax[1,0].set_xticks(range(4),labels);ax[1,0].set_ylabel('Seconds per molecule (mean; IQR shown)');ax[1,0].set_title('C  Clean A800 sampling time')
# D: confirmation endpoints and action
A=['prior_only','uniform_budget30','window_50_80'];labs=['Prior','Uniform\nequal budget','Window\n50–80%'];energy=[cm[a]['clash_energy'] for a in A];path=[cm[a]['actual_path'] for a in A];x=np.arange(3);w=.36
ax[1,1].bar(x-w/2,energy,w,color=[gray,orange,blue]);ax2=ax[1,1].twinx();ax2.bar(x+w/2,path,w,color=['#bbb','#e8b976','#7ea2c5']);ax[1,1].set_xticks(x,labs);ax[1,1].set_ylabel('Final clash energy');ax2.set_ylabel('Realized correction path');ax[1,1].set_title('D  Confirmation endpoint and action')
fig.suptitle('Temporal-window guidance: efficiency evidence',fontsize=14);fig.tight_layout();fig.savefig(PRO/'temporal_efficiency_evidence.png',dpi=300);fig.savefig(PRO/'temporal_efficiency_evidence.pdf')
# manuscript-ready numbers
rows=[]
for split,x in [('development',dev),('confirmation',con)]:
 for metric,z in x['efficiency']['bootstrap_comparison'].items():rows.append({'split':split,'metric':metric,**z})
pd.DataFrame(rows).to_csv(PRO/'efficiency_ratio_bootstrap.csv',index=False)
print(PRO/'temporal_efficiency_evidence.png')
