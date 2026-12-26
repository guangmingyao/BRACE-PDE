"""Deterministic reference and correction norm audit by block product integrals.
Never used by approximation or sample selection.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse
from pathlib import Path
import csv
import numpy as np
from scipy.special import roots_legendre
from b8_data import Data

def reference_norm(d,n,nt):
    P=Data(d);z,w=roots_legendre(n);x=np.stack(np.meshgrid(z,z,indexing='ij'),axis=-1).reshape(-1,2);w=np.outer(w,w).ravel()/4
    z,wt=roots_legendre(nt);t=(z+1)/2;wt=wt/2;J=P.J
    r0=P.initial_remainder(x)[0];r00=w@(r0*r0);Y=[];R=[]
    for tt in t:
        q=P.reference_factor(float(tt),x);r=P.factors(float(tt),x)[6]
        Y.append((w@(q*q))**J)
        a=(w@(r*r))**J;b=np.exp(-2*tt)*r00**J;c=np.exp(-tt)*(w@(r*r0))**J
        R.append(max(0.,a+b-2*c))
    yn=np.sqrt(wt@np.array(Y));rn=np.sqrt(wt@np.array(R))
    return yn,rn,rn/yn

def main():
    p=argparse.ArgumentParser();p.add_argument('--dims',nargs='+',type=int,default=[8,32,100]);p.add_argument('--orders',nargs='+',type=int,default=[32,48]);p.add_argument('--time',type=int,default=96);p.add_argument('--output',default='results/b8_norm_audit.csv');a=p.parse_args();rows=[]
    for d in a.dims:
        for n in a.orders:
            yr,rr,lr=reference_norm(d,n,a.time)
            r=dict(d=d,order=n,time_order=a.time,reference_norm=yr,correction_norm=rr,lift_relative=lr)
            print(r,flush=True);rows.append(r)
    with Path(a.output).open('w',newline='') as f:
        c=csv.DictWriter(f,fieldnames=list(rows[0]));c.writeheader();c.writerows(rows)
if __name__=='__main__':main()
