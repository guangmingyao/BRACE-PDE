"""Matched validation baselines for frozen B6/B7/B8, using legacy primary
validation point counts, time rule, sampler and seed; no use of reference
inside direct approximation. Timings: separate setup/prediction from reference.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,time,csv,json,sys,subprocess
from pathlib import Path
import numpy as np
from scipy import linalg as la
from numpy.polynomial.chebyshev import chebvander
from framework import rms,time_grid,svd_basis
from b6_reference import B6
import resolvent_study as r6
from b8_data import Data,mono
from direct_actions import focused_sample
import b7_solver as r7
from b7_moment import MomentQuadrature
from run_combined import strong
def run(b,d,seed):
    t,wt=time_grid(96);n=8192 if d==8 and b in [6,8] else 4096
    st=time.perf_counter();cpu=time.process_time()
    if b==6:
        p=B6(d);sam=r6.transport_sample if d<=8 else r6.operator_aware_sample if d==32 else r6.masked_transport_sample
        x,w=sam(p,n,seed+9999);C=r6.factor_coefficients(p,192,t);setup=time.perf_counter()-st
        z=np.ones((len(x),len(t)))
        for i in range(d):
            c=C[i%2][0];z*=chebvander(x[:,i],len(c)-1)@c
        sec=time.perf_counter()-st;cs=time.process_time()-cpu
        y=p.exact_matrix(x,t,nx=2401,nq=64);name='direct-factor-semigroup';rank=np.nan
    elif b==8:
        p=Data(d);x,w=focused_sample(p,n,seed+9999);q=x.reshape(-1,2);setup=time.perf_counter()-st
        z=np.column_stack([np.exp((mono(q)@p.coefficients(float(tt))[0]).reshape(-1,p.J).sum(1)) for tt in t])
        sec=time.perf_counter()-st;cs=time.process_time()-cpu
        y=np.column_stack([np.prod(p.reference_factor(float(tt),q).reshape(-1,p.J),axis=1) for tt in t]);name='trace-only-Gaussian';rank=np.nan
    else:
        p=r7.B7(d);D=r7.RidgeDictionary(p,.05,7);Q=MomentQuadrature(d,512)
        V,L=Q.dictionary(D);T=svd_basis(V,L,Q.w,64,.03,1e-10,True);rank=T.shape[1]
        setup=time.perf_counter()-st
        Z,DZ,_,_=strong(V@T,L@T,Q.w,Q.forcing,t,8,32,np.zeros(rank))
        sec=time.perf_counter()-st;cs=time.process_time()-cpu
        x,w=r7.tilted_sample(d,n,seed+9999);val,lv=D.eval(x);z=val@T@Z;y=p.reference(x,t);name='raw-ridge-no-resolvent'
    return dict(benchmark=f'B{b}',d=d,seed=seed,method=name,rank=rank,validation=n,time_nodes=len(t),
           relative_rms=rms(z-y,w,wt)/rms(y,w,wt),sample_ref_norm=rms(y,w,wt),
           setup_and_query_or_recovery_wall=sec,setup_wall=setup,cpu=cs,status='ok')
def main():
    p=argparse.ArgumentParser();p.add_argument('--dims',nargs='+',type=int,default=[8,100]);p.add_argument('--seeds',nargs='+',type=int,default=[314,414,514]);p.add_argument('--benchmarks',nargs='+',type=int,default=[6,7,8]);p.add_argument('--output',default='results/direct_controls');p.add_argument('--worker',nargs=4);a=p.parse_args()
    if a.worker:
        b,d,s,f=a.worker;Path(f).write_text(json.dumps(run(int(b),int(d),int(s))));return
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True);rows=[]
    for b in a.benchmarks:
        for d in a.dims:
            for s in a.seeds:
                f=out/f'B{b}_{d}_{s}.json'
                if not f.exists():
                    q=subprocess.run([sys.executable,__file__,'--worker',str(b),str(d),str(s),str(f)],capture_output=True,text=True)
                    if q.returncode:f.write_text(json.dumps(dict(benchmark=f'B{b}',d=d,seed=s,status='failed',detail=q.stderr)))
                row=json.loads(f.read_text());rows.append(row);print(row,flush=True)
                with (out/'all_records.csv').open('w',newline='') as h:
                    w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
if __name__=='__main__': main()
