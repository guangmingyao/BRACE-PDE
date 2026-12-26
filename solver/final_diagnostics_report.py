"""Regenerate the new controlled tables/figures from preserved raw records."""
from pathlib import Path
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
R=Path(os.environ.get('BRACE_RESULTS_ROOT',root/'results'))
out=Path(os.environ.get('BRACE_REPORT_OUT',root.parent/'report'));out.mkdir(parents=True,exist_ok=True)
r=pd.read_csv(R/'stage2_report/primary_records.csv')
r=r[(r.benchmark.isin(['B6','B7','B8']))&(r.d.isin([8,100]))&(r.method=='repeated')&(r.rank_cap==64)&(r.recovery=='strong')].copy()
r['label']='BRACE cap 64'
b=pd.read_csv(R/'matched_direct/all_records.csv')
b['label']=b.method
f=pd.read_csv(R/'b7_full_strong.csv');f['label']=f.method
z=pd.concat([r,b,f],ignore_index=True)
summary=z.groupby(['benchmark','d','label']).agg(median=('relative_rms','median'),minimum=('relative_rms','min'),maximum=('relative_rms','max'),n=('relative_rms','count'),rank=('rank','median')).reset_index()
summary.to_csv(out/'matched_baselines_summary.csv',index=False)
cases=['b9_pilot_8','b9_rich_8','b9_product_8','b9_confirm','b9_independent']
allb=[]
for k in cases:
    df=pd.read_csv(R/f'{k}/all_records.csv');df['study']=k;allb.append(df)
a=pd.concat(allb,ignore_index=True);a.to_csv(out/'b9_all_records.csv',index=False)
b9=a.groupby(['study','d','method']).agg(median=('relative_rms','median'),minimum=('relative_rms','min'),maximum=('relative_rms','max'),n=('relative_rms','count'),rank=('rank','median'),projection=('projection','median'),wall=('solve_wall','median'),rss=('peak_rss_mib','median')).reset_index()
b9.to_csv(out/'b9_summary.csv',index=False)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(7.1,3.5),layout='constrained')
labels=[];x=np.arange(6)
for i,(case,d) in enumerate([(c,d) for c in ['B6','B7','B8'] for d in [8,100]]):
    labels.append(f'{case}\n{d}D')
    q=summary[(summary.benchmark==case)&(summary.d==d)]
    for j,(lab,col,mark) in enumerate([('BRACE cap 64','#1c5f94','o'),({'B6':'direct-factor-semigroup','B7':'raw-full-ridge-strong','B8':'trace-only-Gaussian'}[case],'#b85820','s')]):
        row=q[q.label==lab].iloc[0];y=row['median']
        ax.errorbar(i+(-.13 if j==0 else .13),y,yerr=[[y-row.minimum],[row.maximum-y]],fmt=mark,color=col,capsize=3,label=('BRACE, cap 64' if j==0 else 'Structure-specific control') if i==0 else None)
ax.set_yscale('log');ax.set_xticks(x,labels);ax.set_ylabel('Relative space–time RMS error');ax.grid(axis='y',alpha=.25);ax.legend(loc='lower left',frameon=False)
fig.savefig(out/'matched_baselines.pdf');fig.savefig(out/'matched_baselines.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(6.8,3.5),layout='constrained')
spec=[('poly-galerkin','Polynomial Galerkin','#777777','x'),('full-galerkin','Raw Fourier Galerkin','#a7804e','D'),('single','Product bank + single','#287c7a','o'),('repeated','Product bank + repeated','#225d9c','s')]
for j,(method,label,col,mark) in enumerate(spec):
    q=b9[(b9.method==method)&(b9.study.isin(['b9_confirm','b9_independent']))]
    y=q['median'].to_numpy();ax.errorbar(q.d.to_numpy()+(-.45+j*.3),y,yerr=[y-q.minimum,q.maximum-y],fmt=mark,color=col,capsize=3,label=label)
ax.set_xticks([8,16]);ax.set_xlabel('Dimension');ax.set_ylabel('Relative space–time RMS error');ax.set_ylim(0,.069);ax.grid(axis='y',alpha=.25);ax.legend(loc='lower right',frameon=False)
fig.savefig(out/'b9_confirmation.pdf');fig.savefig(out/'b9_confirmation.png',dpi=180);plt.close(fig)
print(summary.to_string(index=False));print(b9.to_string(index=False))
