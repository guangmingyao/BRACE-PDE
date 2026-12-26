"""Freeze candidate spaces before rank or time discretization controls.
No reference enters the fitting/selection. Time observations isolate temporal
recovery on an already assembled/compressed common basis; not total solve time.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,time,traceback,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy import linalg as la
from framework import assess,svd_basis,rms,strong,galerkin
from backends import original,b6,b7,b8
from compare_unified import write_csv

def config(b,d,seed,a):
    points=(2048 if b<=5 else 8192 if b==6 else 4096) if d==8 else 4096
    validation=8192 if d==8 and b in (6,8) else 4096
    return SimpleNamespace(benchmark=b,dim=d,seed=seed,points=a.points or points,validation=a.validation or validation,validation_time=96,rank=32,high_rank=64,pt=8,slabs=32,steps=2048,degree=7,max_local=1500,baseline=False,galerkin=False,legacy=False,many=False,b6_nodes=192,b6_quad=36,b7_nodes=a.moment_nodes,b7_spacing=.05,b8_degree=36,b8_high_degree=24,b8_sources=11,b8_high_sources=7,b8_quad=6,b8_high_quad=4)

def candidate(b,d,seed,cfg):
    st=time.perf_counter()
    gen=original(cfg,b,d,seed) if b<=5 else {6:b6,7:b7,8:b8}[b](cfg,d,seed)
    for ctx,c,cap,recs in gen:
        if c.name=='repeated':
            return ctx,c,time.perf_counter()-st
    raise RuntimeError('no repeated candidate')

def time_rows(ctx,c,cap,b,repeats,construction_seconds):
    st=time.perf_counter()
    C=svd_basis(c.V,c.L,ctx.w,cap,c.graph,c.tol,c.normalize)
    V,L,Vv,Lv,Vb=c.transform(C);r=V.shape[1]
    sw=np.sqrt(ctx.w/len(ctx.w));a=la.lstsq(V*sw[:,None],ctx.initial*sw,cond=1e-11)[0] if np.any(ctx.initial) else np.zeros(r)
    basis_seconds=time.perf_counter()-st
    Y=ctx.reference();ref=rms(Y,ctx.wv,ctx.wt);R=Y-ctx.Gv
    cr=rms(R,ctx.wv,ctx.wt)
    # Uniform slab partition on both methods for this control; separately label
    # B5 since the main strong-residual study used quadratic time grading.
    settings=[('strong',p,s,0) for p,s in [(4,8),(6,16),(8,32),(10,64)]]
    settings += [('galerkin',0,0,n) for n in [128,512,2048]]
    for method,p,slabs,n in settings:
        row=dict(benchmark=ctx.name,d=ctx.d,seed=ctx.seed,rank_cap=cap,rank=r,recovery=method,pt=p,slabs=slabs,steps=n,grading=1.,points=ctx.ntrain,validation=ctx.nval,basis_seconds=basis_seconds,shared_candidate_generation_seconds=construction_seconds,timing_repeats=repeats)
        try:
            wall=[];cpu=[];errors=[]
            for j in range(repeats):
                st=time.perf_counter();c0=time.process_time()
                if method=='strong':Z,DZ,_,_=strong(V,L,ctx.w,ctx.F,ctx.t,p,slabs,a)
                else:Z,DZ,_,_=galerkin(V,L,ctx.w,ctx.F,ctx.t,a,n)
                cpu.append(time.process_time()-c0);wall.append(time.perf_counter()-st)
                errors.append(rms(Vv@Z-R,ctx.wv,ctx.wt)/max(ref,1e-300))
            err=float(np.median(errors));row.update(relative_rms=err,correction_relative=rms(Vv@Z-R,ctx.wv,ctx.wt)/max(cr,1e-300),recovery_wall_median=np.median(wall),recovery_wall_min=min(wall),recovery_cpu_median=np.median(cpu),recovery_wall_max=max(wall),status='ok' if np.isfinite(err) and err<1e6 else 'numerical_failure')
            if c.independent_error:row.update(c.independent_error(C,Z))
        except Exception as e:row.update(status='failed',detail=repr(e));traceback.print_exc()
        yield row

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--study',choices=['rank','time','sample','moment'],required=True)
    p.add_argument('--benchmarks',nargs='+',type=int,required=True);p.add_argument('--dims',nargs='+',type=int,required=True);p.add_argument('--seeds',nargs='+',type=int,default=[314])
    p.add_argument('--ranks',nargs='+',type=int,default=[16,32,48,64,96,128]);p.add_argument('--points',type=int);p.add_argument('--validation',type=int);p.add_argument('--moment-nodes',type=int,default=512);p.add_argument('--repeats',type=int,default=3);p.add_argument('--output',required=True)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True);rows=[]
    plan=dict(options={k:v for k,v in vars(a).items() if k!='output'},sha256={k:hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in ['stage2_controls.py','framework.py','backends.py','run_combined.py','benchmarks.py','b6_reference.py','b7_solver.py','b8_data.py']})
    if (out/'plan.json').exists() and json.loads((out/'plan.json').read_text())!=plan:raise ValueError('changed plan; use new directory')
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    for d in a.dims:
        for b in a.benchmarks:
            for seed in a.seeds:
                key=f'B{b}_d{d}_s{seed}';rec=out/(key+'.csv');done=out/(key+'.done')
                if done.exists():continue
                group=[]
                def emit(row):
                    group.append(row);write_csv(rec,group);print(key,a.study,row.get('rank_cap'),row.get('recovery'),row.get('relative_rms'),row['status'],flush=True)
                try:
                    cfg=config(b,d,seed,a);ctx,c,elapsed=candidate(b,d,seed,cfg)
                    if a.study=='time':
                        for r in time_rows(ctx,c,64,b,a.repeats,elapsed):emit(r)
                    else:
                        for cap in (a.ranks if a.study=='rank' else [32,64]):
                            try:
                                r=assess(ctx,c,cap,8,32,'strong',grading=2. if b==5 else 1.)
                                r.update(study=a.study,requested_points=cfg.points,moment_nodes=cfg.b7_nodes,shared_candidate_generation_seconds=elapsed)
                                emit(r)
                            except Exception as e:emit(dict(benchmark=ctx.name,d=d,seed=seed,rank_cap=cap,status='resource_skip' if isinstance(e,ResourceWarning) else 'failed',detail=repr(e)))
                except Exception as e:emit(dict(benchmark=f'B{b}',d=d,seed=seed,status='failed',detail=repr(e)));traceback.print_exc()
                done.write_text('complete')
    import csv
    for rec in sorted(out.glob('B*_d*_s*.csv')):rows+=list(csv.DictReader(rec.open()))
    write_csv(out/'all_records.csv',rows)
if __name__=='__main__':main()
