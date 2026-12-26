"""B7: use complete stably conditioned raw ridge space, no rank truncation
to 64, and high-order direct projected Galerkin. No shifted actions.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np,time,csv,argparse
import b7_solver as r7
from b7_moment import MomentQuadrature
from framework import time_grid,rms
from run_combined import strong
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--dims',nargs='+',type=int,default=[8,100]);p.add_argument('--seeds',nargs='+',type=int,default=[314,414,514]);p.add_argument('--output',default='results/b7_full_strong.csv');a=p.parse_args()
rows=[]
for d in a.dims:
    st=time.perf_counter();P=r7.B7(d);D=r7.RidgeDictionary(P,.05,7);Q=MomentQuadrature(d,512)
    V,L=Q.dictionary(D);T,_=r7.select_basis(V,L,Q.w,.03,1e-10,D.size,normalize=False)
    t,wt=time_grid(96);Z,DZ,_,_=strong(V@T,L@T,Q.w,Q.forcing,t,8,32,np.zeros(T.shape[1]));secs=time.perf_counter()-st
    for s in a.seeds:
        x,w=r7.tilted_sample(d,4096,s+9999);val,lv=D.eval(x);Y=P.reference(x,t);err=rms(val@T@Z-Y,w,wt)/rms(Y,w,wt)
        row=dict(benchmark='B7',d=d,seed=s,method='raw-full-ridge-strong',rank=T.shape[1],relative_rms=err,setup_recovery_wall=secs,deterministic_assembly=True,status='ok')
        rows.append(row);print(row,flush=True)
        with open(a.output,'w',newline='') as f:
            q=csv.DictWriter(f,fieldnames=list(row));q.writeheader();q.writerows(rows)
