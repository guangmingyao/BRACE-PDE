"""Aggregate planned and completed runs; do not count pending runs as successes."""
import argparse,csv,json,statistics,math
from pathlib import Path
from collections import defaultdict

def write(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        if fields:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def report(paths,out):
    out.mkdir(parents=True,exist_ok=True);rows=[]
    for root in paths:
        for i,j in enumerate(json.loads((root/'plan.json').read_text())['jobs']):
            p=root/'records'/f'{i:05d}.json';actual=json.loads(p.read_text()) if p.exists() else {'status':'pending'};rows.append({'fd_step':2e-5,**j,**actual,'actual_steps':actual.get('steps'),'steps':j['steps'],'requested_N':j['N'],'schedule':str(root)})
    for r in rows:
        if r['status']=='ok':
            e=r.get('relative_rms')
            if e is None or not math.isfinite(e) or e>=1e6:
                r['original_status']='ok';r['status']='numerical_failure' if e is None or not math.isfinite(e) else 'numerical_divergence'
    write(out/'all_records.csv',rows)
    keys='schedule case d level study degree time_degree slabs steps rank N sampler validation validation_time fd_step'.split();groups=defaultdict(dict);agg=defaultdict(list)
    for r in rows:
        k=tuple(r.get(x) for x in keys);groups[k+(r['seed'],)][r['config']]=r;agg[k+(r['config'],)].append(r)
    pairs=[]
    for k,g in groups.items():
        for a,b in [('A','B'),('C','D'),('A','C'),('B','D')]:
            if a not in g or b not in g:continue
            x,y=g[a],g[b];z=dict(zip(keys+['seed'],k));z.update(pair=a+b,left_status=x['status'],right_status=y['status'])
            if (a,b) in [('A','B'),('C','D')] and x.get('basis_sha256') and y.get('basis_sha256'):
                z['basis_match']=x['basis_sha256']==y['basis_sha256']
            elif (a,b) not in [('A','B'),('C','D')]:z['basis_match']='not_expected'
            if x['status']==y['status']=='ok':
                for field in ['relative_rms','setup_plus_recovery_seconds','peak_sampled_rss_mib']:
                    v=x.get(field);w=y.get(field);z[field+'_ratio']=w/v if v and w is not None else None
            pairs.append(z)
    write(out/'paired_effects.csv',pairs)
    summary=[]
    for k,g in agg.items():
        ok=[r for r in g if r['status']=='ok' and r.get('relative_rms') is not None];z=dict(zip(keys+['config'],k));z.update(planned=len(g),completed=len(ok),numerical_failures=sum(r['status'] in ('numerical_failure','numerical_divergence') for r in g),pending=sum(r['status']=='pending' for r in g))
        for field in ['relative_rms','setup_plus_recovery_seconds','peak_sampled_rss_mib','spatial_rank','local_unknowns','provider_requests']:
            vs=[r[field] for r in ok if r.get(field) is not None]
            if vs:z[field+'_median']=statistics.median(vs);z[field+'_max']=max(vs)
        summary.append(z)
    write(out/'summary.csv',summary)
    targets=[]
    for target in [1e-2,1e-3,1e-4,1e-5,1e-6,1e-8]:
        best={}
        for r in summary:
            if r['completed']!=r['planned'] or r.get('relative_rms_max',float('inf'))>target:continue
            k=(r['case'],r['d'],r['config'],r['sampler'],r['validation'],r['validation_time'])
            if k not in best or r['setup_plus_recovery_seconds_median']<best[k]['setup_plus_recovery_seconds_median']:best[k]=r
        targets.extend(dict(target=target,**r) for r in best.values())
    write(out/'time_to_accuracy.csv',targets)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--output',type=Path,default=Path('report'));a=p.parse_args();report(a.paths,a.output)
