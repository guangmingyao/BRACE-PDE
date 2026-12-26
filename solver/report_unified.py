"""Aggregate fixed protocols, preserve failed rows, never pick the best seed/rank."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

def load_reports(paths):
    frames=[]
    for p in paths:
        f=Path(p)
        if f.is_dir():f=f/'all_records.csv'
        z=pd.read_csv(f);z['run_folder']=f.parent.name;frames.append(z)
    d=pd.concat(frames,ignore_index=True)
    for v in ['rank','rank_cap','relative_rms','correction_relative','deterministic_rms','raw_candidates','projection','group_wall_seconds','group_peak_rss_mib']:
        if v not in d:d[v]=np.nan
        d[v]=pd.to_numeric(d[v],errors='coerce')
    return d

def label(r):
    m=r.method;rec=r.get('recovery','')
    if m in ['lift','structured','legacy-union']:return m if m=='lift' else f'{m}/{rec}'
    if m=='repeated' and rec=='strong' and r.rank_cap not in (32,64):return 'repeated/strong/matched-rank-request'
    if m in ['single','repeated','many-single']:return f'{m}/{rec}/cap{int(r.rank_cap)}' if pd.notna(r.rank_cap) else m
    return str(m)

def reports(d,out):
    out.mkdir(parents=True,exist_ok=True)
    d=d.copy();d['comparison']=d.apply(label,axis=1);d.to_csv(out/'all_records.csv',index=False)
    s=[]
    for (b,k,m),g in d.groupby(['benchmark','d','comparison'],dropna=False):
        good=g[(g.status=='ok')&np.isfinite(g.relative_rms)]
        def stat(key,fn):return fn(good[key].dropna()) if good[key].notna().any() else np.nan
        s.append(dict(benchmark=b,d=k,comparison=m,n_rows=len(g),n_ok=len(good),n_seeds=good.seed.nunique(),rank_median=stat('rank',np.median),error_median=stat('relative_rms',np.median),error_min=stat('relative_rms',np.min),error_max=stat('relative_rms',np.max),correction_median=stat('correction_relative',np.median),deterministic_median=stat('deterministic_rms',np.median),projection_median=stat('projection',np.median),statuses=';'.join(f'{k}:{v}' for k,v in g.status.value_counts().items())))
    pd.DataFrame(s).to_csv(out/'summary.csv',index=False)
    pairs=[]
    for (b,k,seed,run),g in d.groupby(['benchmark','d','seed','run_folder']):
        g=g[(g.status=='ok')&np.isfinite(g.relative_rms)]
        def pick(m,cap=None,rec='strong'):
            x=g[(g.method==m)&(g.recovery==rec)]
            if cap is not None:x=x[x.rank_cap==cap]
            return None if x.empty else x.iloc[0]
        def compare(kind,a,c):
            if a is None or c is None:return
            pairs.append(dict(benchmark=b,d=k,seed=seed,run_folder=run,contrast=kind,method_a=a.comparison,method_b=c.comparison,rank_a=a['rank'],rank_b=c['rank'],raw_a=a.raw_candidates,raw_b=c.raw_candidates,rank_equal=a['rank']==c['rank'],candidate_count_equal=(a.raw_candidates==c.raw_candidates) if pd.notna(a.raw_candidates) and pd.notna(c.raw_candidates) else np.nan,error_a=a.relative_rms,error_b=c.relative_rms,error_ratio_a_over_b=a.relative_rms/max(c.relative_rms,1e-300)))
        a=pick('single',32);r=pick('repeated',32);h=pick('repeated',64);many=pick('many-single',32)
        compare('same requested rank cap 32: single/repeated',a,r)
        if a is not None:
            z=g[(g.method=='repeated')&(g.recovery=='strong')&(g['rank']==a['rank'])]
            if not z.empty:compare('same attained spatial rank: single/repeated',a,z.iloc[0])
        compare('same requested rank cap 32: many distinct shifts/repeated',many,r)
        compare('rank refinement 32/64',r,h)
        compare('same basis strong/Galerkin',r,pick('repeated',32,'galerkin'))
        compare('structured strong/repeated cap64',pick('structured'),h)
        compare('legacy union strong/repeated cap64',pick('legacy-union'),h)
    pd.DataFrame(pairs).to_csv(out/'paired_effects.csv',index=False)
    # Explicit fixed high-rank configuration, not the minimum error at each case.
    main=d[d.comparison.isin(['lift','structured/strong','structured/galerkin','legacy-union/strong','single/strong/cap32','repeated/strong/cap32','repeated/strong/cap64','many-single/strong/cap32'])]
    main.to_csv(out/'primary_records.csv',index=False)
    rows=d.groupby(['benchmark','d','seed','run_folder']).agg(n_records=('status','size'),n_ok=('status',lambda z:(z=='ok').sum()),group_wall_seconds=('group_wall_seconds','max'),group_peak_rss_mib=('group_peak_rss_mib','max')).reset_index()
    rows.to_csv(out/'run_coverage.csv',index=False)
    # Optional chart: one 8D panel, and scaling of repeated cap64 only.
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        sm=pd.DataFrame(s)
        fig,ax=plt.subplots(figsize=(10.5,4.9),layout='constrained')
        names=['structured/strong','legacy-union/strong','single/strong/cap32','repeated/strong/cap32','repeated/strong/cap64','many-single/strong/cap32']
        labs=['Structured','Legacy SI+OA','Single action','Repeated, cap 32','Repeated, cap 64','Many shifts, cap 32']
        for j,(name,l) in enumerate(zip(names,labs)):
            q=sm[(sm.d==8)&(sm.comparison==name)].sort_values('benchmark')
            if len(q):ax.plot([int(v[1:])+(j-2.5)*.11 for v in q.benchmark],q.error_median,'o',label=l,ms=5)
        ax.set_yscale('log');ax.set_xticks(range(1,9),[f'B{i}' for i in range(1,9)]);ax.set_ylabel('Median relative space–time RMS');ax.grid(True,which='major',alpha=.3);ax.legend(ncol=2,fontsize=8);fig.savefig(out/'errors_8D.png',dpi=180);plt.close(fig)
        fig,ax=plt.subplots(figsize=(6.5,4.3),layout='constrained')
        for b in ['B6','B7','B8']:
            q=sm[(sm.benchmark==b)&(sm.comparison=='repeated/strong/cap64')].sort_values('d')
            if len(q):ax.plot(q.d,q.error_median,'o-',label=b)
        ax.set_yscale('log');ax.set_xlabel('Dimension');ax.set_ylabel('Relative space–time RMS');ax.grid(True,alpha=.3);ax.legend();fig.savefig(out/'extension_scaling.png',dpi=180);plt.close(fig)
    except ImportError:pass
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('runs',nargs='+');p.add_argument('--output',default='results/report');a=p.parse_args();reports(load_reports(a.runs),Path(a.output))
