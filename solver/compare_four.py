"""Four controlled comparisons v2; explicit resolution and FD controls."""
import argparse, csv, hashlib, itertools, json, math, os, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
METHODS={'A':'full-galerkin','B':'full-strong','C':'combined-galerkin','D':'combined-union'}
CASES=['heat','reaction','correlated','nonseparable','nonsmooth']
KERNELS=['benchmarks.py','run_combined.py','combined_space.py','legacy_core.py','legacy_resolvent.py','run.py','compare_four.py','report_four.py']

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def atomic(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(path)
def budget(d,p):return 2**math.ceil(math.log2(max(256,4*(1+d*p+d//2*p*(p-1)//2))))
def settings(a):
    for d,case,seed,level in itertools.product(a.dims,a.cases,a.seeds,a.levels):
        fine=level=='fine';base=dict(d=d,case=case,seed=seed,level=level,study=a.study,degree=7 if fine else 3,time_degree=6 if fine else 4,slabs=16 if fine else 8,steps=512 if fine else 128,rank=12 if fine else 8,validation=a.validation,validation_time=a.validation_time,sampler=a.sampler,max_coeff=a.max_coeff)
        base['fd_step']=a.fd_step
        for name in ('degree','time_degree','slabs','steps','rank'):
            if getattr(a,name) is not None:base[name]=getattr(a,name)
        base['N']=a.points or budget(d,base['degree']); variants=[{}]
        if a.study=='space':variants=[dict(degree=p,N=budget(d,9)) for p in (3,5,7,9)]
        elif a.study=='time':variants=[dict(slabs=k,steps=32*k) for k in (4,8,16,32)]
        elif a.study=='time-degree':variants=[dict(time_degree=p) for p in (3,4,6,8)]
        elif a.study=='sampling':variants=[dict(N=base['N']*k) for k in (1,2,4)]
        elif a.study=='rank':variants=[dict(rank=r) for r in (4,8,12,16,24)]
        elif a.study=='fd-step':variants=[dict(fd_step=h) for h in a.fd_steps]
        for v,config in itertools.product(variants,a.configs):
            if a.study in ('rank','fd-step') and config in 'AB':continue
            if a.study=='time-degree' and config in 'AC':continue
            j={**base,**v,'config':config,'method':METHODS[config],'spectra':a.spectra}
            if a.points and a.study!='sampling':j['N']=a.points
            yield j

def worker(j,path):
    import run_combined as r
    import numpy as np
    from types import SimpleNamespace
    metrics={}
    def wrap(fn):
        def call(V,L,w,Ffun,t,*args):
            initial=args[-1] if fn.__name__=='strong' else args[0]
            h=hashlib.sha256()
            for arr in (V,L,w,initial):
                arr=np.ascontiguousarray(arr);h.update(str(arr.shape).encode());h.update(arr.tobytes())
            metrics['basis_sha256']=h.hexdigest();metrics['local_unknowns']=V.shape[1]*(args[0] if fn.__name__=='strong' else 1)
            st=time.perf_counter();out=fn(V,L,w,Ffun,t,*args);metrics['recovery_wall_seconds']=time.perf_counter()-st
            metrics['coefficient_max_abs']=float(np.max(np.abs(out[0])))
            metrics['coefficients_finite']=bool(np.isfinite(out[0]).all() and np.isfinite(out[1]).all())
            if j.get('spectra') and fn.__name__=='galerkin':
                from scipy import linalg as la
                st=time.perf_counter()
                X=V*np.sqrt(w[:,None]/len(w));Y=L*np.sqrt(w[:,None]/len(w))
                H=la.pinv(X)@Y;lam=la.eigvals(H);sv=la.svdvals(X)
                metrics.update(projected_min_real_eig=float(lam.real.min()),projected_max_abs_eig=float(np.abs(lam).max()),sampled_basis_condition=float(sv[0]/sv[-1]) if sv[-1]>0 else float('inf'),cn_spectral_radius=float(np.max(np.abs((1-lam/(2*args[1]))/(1+lam/(2*args[1]))))),spectral_diagnostic_seconds=time.perf_counter()-st)
            return out
        return call
    r.strong=wrap(r.strong);r.galerkin=wrap(r.galerkin)
    args=SimpleNamespace(**j,methods=[j['method']],grid=18,grid_cap=15000)
    rows=[];st=time.perf_counter();r.run(r.PDE(j['d'],j['case']),args,j['seed'],rows.append)
    row={**j,**rows[0],**metrics,'worker_compute_seconds':time.perf_counter()-st}
    if row['status']=='ok':
        row['setup_plus_recovery_seconds']=row['setup_seconds']+metrics['recovery_wall_seconds']
        err=row.get('relative_rms')
        if err is None or not np.isfinite(err) or not metrics.get('coefficients_finite',True):
            row['status']='numerical_failure';row['failure_reason']='nonfinite error or coefficients'
        elif err>=1e6:
            row['status']='numerical_divergence';row['failure_reason']='relative RMS >= 1e6 (post-solve benchmark classification)'
    for k,v in list(row.items()):
        if isinstance(v,np.generic):v=v.item()
        row[k]=None if isinstance(v,float) and not math.isfinite(v) else v
    atomic(path,row)

def main():
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        worker(json.loads(Path(sys.argv[2]).read_text()),Path(sys.argv[3]));return
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',choices=['smoke','full'],default='full');p.add_argument('--levels',nargs='+',choices=['coarse','fine']);p.add_argument('--study',choices=['main','space','time','time-degree','sampling','rank','fd-step'],default='main');p.add_argument('--dims',nargs='+',type=int);p.add_argument('--cases',nargs='+',choices=CASES,default=CASES);p.add_argument('--configs',nargs='+',choices=METHODS,default=list(METHODS));p.add_argument('--seeds',nargs='+',type=int);p.add_argument('--sampler',choices=['mixture','sobol','iid','cartesian'],default='mixture');p.add_argument('--points',type=int);p.add_argument('--validation',type=int);p.add_argument('--validation-time',type=int);p.add_argument('--max-coeff',type=int,default=3600);p.add_argument('--memory-gb',type=float,default=3);p.add_argument('--timeout',type=float,default=900);p.add_argument('--output',default='results_four');p.add_argument('--dry-run',action='store_true');p.add_argument('--retry-non-ok',action='store_true');
    for name in ('degree','time-degree','slabs','steps','rank'):p.add_argument('--'+name,type=int)
    p.add_argument('--fd-step',type=float,default=2e-5);p.add_argument('--fd-steps',type=float,nargs='+',default=[2e-5,1e-4,3e-4,1e-3,3e-3,1e-2]);p.add_argument('--spectra',action='store_true');a=p.parse_args()
    for name in ('degree','time_degree','slabs','steps','rank','points','validation','validation_time','max_coeff'):
        if getattr(a,name) is not None and getattr(a,name)<=0:p.error(name+' must be positive')
    if any(not math.isfinite(h) or h<=0 for h in [a.fd_step]+a.fd_steps):p.error('FD steps must be finite and positive')
    varied={'space':('degree',),'time':('slabs','steps'),'time-degree':('time_degree',),'rank':('rank',)}
    if any(getattr(a,k) is not None for k in varied.get(a.study,())):p.error('Do not override the factor being varied')
    a.dims=a.dims or ([1] if a.profile=='smoke' else [1,2,3,8,16,32,50,100]);a.seeds=a.seeds or ([42] if a.profile=='smoke' else [42,142,242]);a.levels=a.levels or (['fine'] if a.study!='main' else ['coarse'] if a.profile=='smoke' else ['coarse','fine']);a.validation=a.validation or (128 if a.profile=='smoke' else 2048);a.validation_time=a.validation_time or (24 if a.profile=='smoke' else 128)
    if a.sampler=='cartesian' and max(a.dims)>3:p.error('Cartesian sampling limited to d<=3')
    if a.sampler=='mixture' and a.points and a.points%2:p.error('mixture needs even point count')
    jobs=list(settings(a));
    if not jobs:p.error('No applicable configurations for this study')
    out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
    for sub in ['records','jobs','logs']:(out/sub).mkdir(exist_ok=True)
    plan={'version':'BA_four_comparison_v2','kernels':{k:digest(ROOT/k) for k in KERNELS},'jobs':jobs};pp=out/'plan.json'
    if pp.exists() and json.loads(pp.read_text())!=plan:p.error('Plan changed; choose a new output folder')
    atomic(pp,plan);print(f'{len(jobs)} planned configurations',flush=True)
    if a.dry_run:return
    import psutil
    from report_four import report
    for i,j in enumerate(jobs):
        key=f'{i:05d}';dest=out/'records'/f'{key}.json';job=out/'jobs'/f'{key}.json';atomic(job,j)
        if dest.exists() and (not a.retry_non_ok or json.loads(dest.read_text())['status']=='ok'):continue
        st=time.perf_counter();peak=0;reason=None
        with (out/'logs'/f'{key}.log').open('w') as log:
            child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker',str(job),str(dest)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            proc=psutil.Process(child.pid)
            try:
                while child.poll() is None:
                    try:peak=max(peak,proc.memory_info().rss)
                    except psutil.NoSuchProcess:pass
                    if peak>a.memory_gb*1024**3:reason='memory_limit'
                    elif time.perf_counter()-st>a.timeout:reason='timeout'
                    if reason:child.kill();break
                    time.sleep(.05)
                child.wait()
            except KeyboardInterrupt:
                child.kill();child.wait();raise
        row=json.loads(dest.read_text()) if dest.exists() and child.returncode==0 and reason is None else {**j,'status':reason or 'process_failed','detail':f'child exit {child.returncode}'}
        row.update(process_wall_seconds=time.perf_counter()-st,peak_sampled_rss_mib=peak/1024**2);atomic(dest,row)
        print(f'{i+1}/{len(jobs)} {j["case"]} {j["d"]}D {j["config"]}: {row["status"]} {row.get("relative_rms","")}',flush=True)
    report([out],out/'report')
if __name__=='__main__':main()
