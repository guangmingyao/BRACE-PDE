"""Report the frozen primary configurations, with explicit seed counts and separate refinement studies."""
from pathlib import Path
import os
import pandas as pd
import numpy as np
from report_unified import reports,load_reports
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
R=Path(os.environ.get('BRACE_RESULTS_ROOT',root/'results'))
dirs=['original8_control','original8_replication','original16_pilot','b6_8_control','b6_8_third','b7_8_control','b7_8_third','b8_8_control','b8_8_third','extensions_scaling']
dirs += [p.name for p in sorted(R.glob('scale2*'))]
if (R/'legacy_extension8'/'all_records.csv').is_file():
    dirs.append('legacy_extension8')
out=R/'stage2_report';out.mkdir(exist_ok=True)
d=load_reports([R/x for x in dirs])
reports(d,out)
s=pd.read_csv(out/'summary.csv')
primary=s[s.comparison=='repeated/strong/cap64'].copy()
primary.to_csv(out/'primary_scaling.csv',index=False)
# Include only finished refinement groups.
frames=[]
for p in sorted(R.glob('refine*/B*.csv')):
    if p.with_suffix('.done').exists():
        z=pd.read_csv(p);z['study_folder']=p.parent.name;frames.append(z)
q=pd.concat(frames,ignore_index=True)
q.to_csv(out/'completed_refinements.csv',index=False)
t=q[q.study_folder=='refine_time8']
rows=[]
for (b,rec),g in t.groupby(['benchmark','recovery']):
    for tol in [1e-3,1e-4,1e-5,1e-6]:
        a=g[(g.status=='ok')&(g.relative_rms<=tol)].sort_values('recovery_cpu_median')
        if a.empty: rows.append(dict(benchmark=b,recovery=rec,target=tol,status='unreached'));continue
        row=a.iloc[0]
        rows.append(dict(benchmark=b,recovery=rec,target=tol,status='reached',relative_rms=row.relative_rms,pt=row.pt,slabs=row.slabs,steps=row.steps,cpu_seconds=row.recovery_cpu_median,wall_seconds=row.recovery_wall_median,rank=row['rank']))
pd.DataFrame(rows).to_csv(out/'time_to_accuracy_recovery_only.csv',index=False)
# Plot all individual seeds, not just the median.
fig,ax=plt.subplots(figsize=(7,4.6),layout='constrained')
for i,b in enumerate(['B6','B7','B8']):
    z=primary[primary.benchmark==b].sort_values('d');x=z.d.values+(i-1)*.6
    ax.errorbar(x,z.error_median,yerr=[z.error_median-z.error_min,z.error_max-z.error_median],fmt='o-',capsize=3,label=b)
ax.set_yscale('log');ax.set(xlabel='Spatial dimension',ylabel='Relative space–time RMS error',xticks=[8,32,50,100]);ax.grid(axis='y',alpha=.25);ax.legend();fig.savefig(out/'extension_scaling_ranges.pdf');plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(10,3.2),sharey=True,layout='constrained')
for b,ax in zip(['B6','B7','B8'],axs):
    for k,g in q[(q.study_folder.str.startswith('refine_rank'))&(q.benchmark==b)].groupby('d'):
        ax.plot(g.rank_cap,g.relative_rms,'o-',label=f'{k}D')
    ax.set(yscale='log',xlabel='Requested rank cap',title=b);ax.grid(alpha=.25);ax.legend(fontsize=8)
axs[0].set_ylabel('Relative space–time RMS error')
fig.savefig(out/'rank_refinement.pdf');plt.close(fig)
print(primary[['benchmark','d','n_seeds','rank_median','error_median','error_min','error_max']].to_string(index=False))
