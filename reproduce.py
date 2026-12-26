"""Cross-platform entry point. Archive records are never replaced by new solves."""
import argparse, itertools, json, os, shlex, subprocess, sys, shutil, hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
solver=root/'solver'; archive=solver/'results'; replay=root/'reproduction'
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
def run(script,args=(), cwd=solver, dry=False, extra=None):
    cmd=[sys.executable,str(cwd/script),*map(str,args)]
    print(shlex.join(cmd),flush=True)
    if not dry:subprocess.run(cmd,cwd=cwd,env={**env,**(extra or {})},check=True)
def opts(mapping):
    args=[]
    for k,v in mapping.items():
        if v is None:continue
        key='--'+k.replace('_','-')
        if isinstance(v,bool):
            if v:args.append(key)
            elif k=='baseline':args.append('--no-baseline')
        elif isinstance(v,list):args.extend([key,*map(str,v)])
        else:args.extend([key,str(v)])
    return args
def unique(rows,k):return list(dict.fromkeys(r[k] for r in rows))
def check_hashes(plan):
    for k,v in plan.get('sha256',{}).items():
        if hashlib.sha256((solver/k).read_bytes()).hexdigest()!=v:
            raise ValueError('Frozen kernel hash differs: '+k)
def command(folder):
    out=replay/folder; plan=json.loads((archive/folder/'plan.json').read_text())
    if isinstance(plan,dict):
        check_hashes(plan)
        if folder=='legacy_extension8':
            if hashlib.sha256((solver/'extend_legacy8.py').read_bytes()).hexdigest()!=plan['script_sha256']:
                raise ValueError('Legacy extension script hash differs')
            return 'extend_legacy8.py',opts(dict(benchmarks=plan['benchmarks'],seeds=plan['seeds']))+['--output',out]
        if 'options' in plan:return 'stage2_controls.py',opts(plan['options'])+['--output',out]
        rows=plan['jobs']
        b,d,s=[unique(rows,k) for k in ['benchmark','dim','seed']]
        fixed={k:v for k,v in rows[0].items() if k not in ['benchmark','dim','seed']}
        expect=[dict(fixed,benchmark=i,dim=j,seed=k) for j,i,k in itertools.product(d,b,s)]
        if rows!=expect:raise ValueError('Nonrectangular or mixed settings: '+folder)
        opt=dict(fixed,benchmarks=b,dims=d,seeds=s)
        return 'compare_unified.py',opts(opt)+['--output',out]
    rows=plan
    var=['d','seed','rank','method']
    fixed={k:v for k,v in rows[0].items() if k not in var}
    d,s,m,r=[unique(rows,k) for k in ['d','seed','method','rank']]
    expect=[dict(fixed,d=di,seed=si,method=mi,rank=ri) for di,si,mi in itertools.product(d,s,m) for ri in (r[:1] if mi in ('poly-galerkin','full-galerkin') else r)]
    if rows!=expect:raise ValueError('Nonrectangular B9 plan: '+folder)
    fixed['points']=fixed.pop('n');fixed['validation']=fixed.pop('nv')
    return 'b9_study.py',opts(dict(fixed,dims=d,seeds=s,methods=m,ranks=r))+['--output',out]
def report(source):
    target=archive if source=='archive' else replay
    reportout=root/'report' if source=='archive' else replay/'report'
    tableout=root/'manuscript'/'tables' if source=='archive' else replay/'tables'
    config={'BRACE_RESULTS_ROOT':str(target),'BRACE_REPORT_OUT':str(reportout),'BRACE_TABLE_OUT':str(tableout)}
    run('summarize_stage2.py',extra=config);run('final_diagnostics_report.py',extra=config);run('amc_tables.py',extra=config)
    if source=='archive':
        out=root/'manuscript/figures/BenchmarkProfiles'
        for f in ['errors_8D.png','extension_scaling_ranges.pdf','rank_refinement.pdf']:
            shutil.copy2(archive/'stage2_report'/f,out/f)
        for f in ['matched_baselines.pdf','b9_confirmation.pdf']:shutil.copy2(reportout/f,out/f)
        run('amc_profiles.py')
        run('amc_compact_figures.py')
        run('final_explanatory_figures.py')
        run('generate_profiles.py',cwd=root/'manuscript/profile_code')
        run('brace_extension_profiles.py',['--output',out/'BRACE_extensions_2D.pdf'])
    print('Reports and table rows generated in',tableout)
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['report','smoke','list','plan','replay','full','verify'])
    p.add_argument('--groups',nargs='+');p.add_argument('--source',choices=['archive','replay'],default='archive')
    p.add_argument('--memory-gb',type=float,default=8);p.add_argument('--timeout',type=float,default=3600)
    a=p.parse_args();groups=[q.parent.name for q in sorted(archive.glob('*/plan.json'))]+['matched_direct','b7_full_strong']
    if a.mode=='list':print('\n'.join(groups));return
    if a.mode=='report':report(a.source);return
    if a.mode in ['smoke','verify']:
        print('Running unit tests',flush=True)
        subprocess.run([sys.executable,'-m','unittest','discover','-v','-p','test_*.py'],cwd=solver,env=env,check=True)
        if a.mode=='verify':
            run('recheck_examples.py',cwd=root/'verification')
            run('recheck_b6_lift.py',cwd=root/'verification')
            return
        run('compare_unified.py',['--benchmarks',1,'--dims',8,'--seeds',314,'--points',256,'--validation',256,'--validation-time',16,'--rank',8,'--high-rank',12,'--pt',4,'--slabs',8,'--no-baseline','--output',replay/'smoke'])
        return
    selection=a.groups or groups
    bad=set(selection)-set(groups)
    if bad:p.error('Unknown groups: '+str(bad))
    if a.mode=='replay' and not a.groups:p.error('Specify --groups or use full')
    for g in selection:
        if g=='matched_direct':
            script,args='direct_controls.py',['--output',replay/g]
        elif g=='b7_full_strong':
            script,args='b7_full_strong.py',['--output',replay/'b7_full_strong.csv']
        else:
            script,args=command(g)
            if script in ['compare_unified.py','b9_study.py']:args+=['--memory-gb',a.memory_gb,'--timeout',a.timeout]
        run(script,args,dry=a.mode=='plan')
    if a.mode=='full' and not a.groups:report('replay')
if __name__=='__main__':main()
