"""Reproducible B1--B8 controlled suite. Separate isolated job per case/d/seed;
checkpoints atomic CSV; frozen job plan; no validation-reference tuning."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,json,time,sys,hashlib,subprocess,traceback,math
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parent
def write_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(rows)
    tmp.replace(path)
def worker(cfg,path):
    from backends import original,b6,b7,b8,CASES
    from framework import assess,rms
    from run_combined import run
    from benchmarks import PDE
    import numpy as np
    a=SimpleNamespace(**cfg);b,d,seed=a.benchmark,a.dim,a.seed
    rows=[];start=time.perf_counter();single=None;lift=False
    def emit(row):
        rows.append(dict(row));write_csv(path,rows);print(row.get('benchmark'),row.get('d'),row.get('seed'),row.get('method'),row.get('recovery'),row.get('rank'),row.get('status'),row.get('relative_rms'),flush=True)
    try:
        gen=original(a,b,d,seed) if b<=5 else {6:b6,7:b7,8:b8}[b](a,d,seed)
        for ctx,c,cap,recs in gen:
            if not lift:
                Y=ctx.reference();err=rms(Y-ctx.Gv,ctx.wv,ctx.wt)/rms(Y,ctx.wv,ctx.wt)
                emit(dict(benchmark=ctx.name,d=d,seed=seed,method='lift',recovery='none',rank=0,relative_rms=err,correction_relative=1.,true_lift_relative=ctx.true_lift_relative,status='ok',points=a.points,validation=a.validation,backend=ctx.sampler))
                lift=True
            if isinstance(c,tuple):
                # Preserved legacy C/D (source+OA), using original provider and
                # exactly the same sampling seed and time discretization.
                opt=SimpleNamespace(d=d,case=CASES[b-1],N=a.points,validation=a.validation,validation_time=a.validation_time,sampler='mixture',degree=a.degree,rank=12,fd_step=.001,time_degree=a.pt,slabs=a.slabs,steps=a.steps,methods=['combined-union']+(['combined-galerkin'] if a.galerkin else []),grid=10,grid_cap=15000,max_coeff=a.max_local)
                def out(r):
                    row={**r,'benchmark':'B'+str(b),'method':'legacy-union','recovery':'galerkin' if r['method'].endswith('galerkin') else 'strong','rank':r.get('spatial_rank'),'backend':'V2 SI + OA, fd_step=.001','points':a.points,'validation':a.validation}
                    emit(row)
                run(PDE(d,CASES[b-1]),opt,seed,out)
                continue
            if c.name=='structured' and not a.baseline:continue
            jobs=[(cap,rec) for rec in recs]
            if c.name=='repeated' and cap==a.rank and single is not None and single<cap:jobs.append((single,'strong'))
            for cc,rec in jobs:
                try:
                    out=assess(ctx,c,cc,a.pt,a.slabs,rec,a.steps,2. if b==5 and c.name!='structured' and rec=='strong' else 1.,a.max_local)
                    out['requested_equal_rank']=bool(c.name=='repeated' and cc==single);emit(out)
                    if c.name=='single' and rec=='strong':single=out['rank']
                except Exception as e:
                    emit(dict(benchmark=ctx.name,d=d,seed=seed,method=c.name,recovery=rec,rank_cap=cc,status='resource_skip' if isinstance(e,ResourceWarning) else 'failed',detail=repr(e)));traceback.print_exc()
    except Exception as e:
        emit(dict(benchmark='B'+str(b),d=d,seed=seed,method='setup',status='resource_skip' if isinstance(e,ResourceWarning) else 'failed',detail=repr(e)));traceback.print_exc()
    print('job complete',b,d,seed,time.perf_counter()-start,flush=True)
def main():
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        worker(json.loads(Path(sys.argv[2]).read_text()),Path(sys.argv[3]));return
    p=argparse.ArgumentParser();p.add_argument('--benchmarks',nargs='+',type=int,default=list(range(1,9)));p.add_argument('--dims',nargs='+',type=int,default=[8]);p.add_argument('--seeds',nargs='+',type=int,default=[314,414,514])
    p.add_argument('--points',type=int,default=4096);p.add_argument('--validation',type=int,default=8192);p.add_argument('--validation-time',type=int,default=96);p.add_argument('--rank',type=int,default=32);p.add_argument('--high-rank',type=int,default=64);p.add_argument('--pt',type=int,default=8);p.add_argument('--slabs',type=int,default=32);p.add_argument('--steps',type=int,default=2048);p.add_argument('--degree',type=int,default=7);p.add_argument('--max-local',type=int,default=1500)
    p.add_argument('--baseline',action=argparse.BooleanOptionalAction,default=True);p.add_argument('--galerkin',action='store_true');p.add_argument('--legacy',action='store_true');p.add_argument('--many',action='store_true');p.add_argument('--b6-nodes',type=int,default=192);p.add_argument('--b6-quad',type=int,default=36);p.add_argument('--b7-nodes',type=int,default=512);p.add_argument('--b7-spacing',type=float,default=.05);p.add_argument('--b8-degree',type=int,default=36);p.add_argument('--b8-high-degree',type=int,default=24);p.add_argument('--b8-sources',type=int,default=11);p.add_argument('--b8-high-sources',type=int,default=7);p.add_argument('--b8-quad',type=int,default=6);p.add_argument('--b8-high-quad',type=int,default=4)
    p.add_argument('--timeout',type=float,default=1800);p.add_argument('--memory-gb',type=float,default=6.);p.add_argument('--output',default='results/main');p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    if any(b<1 or b>8 for b in a.benchmarks) or any(d<2 or (d%2 and 8 in a.benchmarks) for d in a.dims):p.error('B1--B8; dims >=2; B8 even dimensions')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True);(out/'jobs').mkdir(exist_ok=True);(out/'logs').mkdir(exist_ok=True);(out/'records').mkdir(exist_ok=True)
    base={k:v for k,v in vars(a).items() if k not in ('benchmarks','dims','seeds','dry_run','output','timeout','memory_gb')}
    jobs=[dict(base,benchmark=b,dim=d,seed=s) for d in a.dims for b in a.benchmarks for s in a.seeds]
    kernels=['framework.py','backends.py','compare_unified.py','benchmarks.py','run_combined.py','b6_reference.py','b7_solver.py','b7_moment.py','b8_data.py','direct_actions.py','resolvent_study.py','block_auxiliary.py','combined_space.py','run.py','weighted_pilot.py']
    plan={'jobs':jobs,'sha256':{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in kernels}}
    pp=out/'plan.json'
    if pp.exists() and json.loads(pp.read_text())!=plan:p.error('experiment plan changed; select new output directory')
    pp.write_text(json.dumps(plan,indent=2));print(len(jobs),'planned job groups',flush=True)
    if a.dry_run:return
    import psutil
    for i,j in enumerate(jobs):
        key=f"B{j['benchmark']}_d{j['dim']}_s{j['seed']}";done=out/'jobs'/f'{key}.done';rec=out/'records'/f'{key}.csv';job=out/'jobs'/f'{key}.json';job.write_text(json.dumps(j))
        if done.exists():continue
        st=time.perf_counter();peak=0;reason=None
        with (out/'logs'/f'{key}.log').open('w') as f:
            q=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker',str(job.resolve()),str(rec.resolve())],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
            proc=psutil.Process(q.pid)
            try:
                while q.poll() is None:
                    try:peak=max(peak,proc.memory_info().rss)
                    except psutil.NoSuchProcess:pass
                    if peak>a.memory_gb*2**30:reason='memory_limit'
                    elif time.perf_counter()-st>a.timeout:reason='timeout'
                    if reason:q.kill();break
                    time.sleep(.1)
                q.wait()
            except KeyboardInterrupt:q.kill();q.wait();raise
        rows=list(csv.DictReader(rec.open())) if rec.exists() else []
        if reason or q.returncode!=0:rows.append(dict(benchmark='B'+str(j['benchmark']),d=j['dim'],seed=j['seed'],method='job',status=reason or 'process_failed'))
        for r in rows:r.update(group_wall_seconds=time.perf_counter()-st,group_peak_rss_mib=peak/2**20)
        write_csv(rec,rows);done.write_text('complete')
        allrows=[]
        for pth in sorted((out/'records').glob('*.csv')):allrows.extend(csv.DictReader(pth.open()))
        write_csv(out/'all_records.csv',allrows)
        print(i+1,'/',len(jobs),key,[(r.get('method'),r.get('rank'),r.get('relative_rms'),r.get('status')) for r in rows],flush=True)
if __name__=='__main__':main()
