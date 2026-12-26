"""Deterministic separable quadrature for reference and lift-defect norms;
compares independent validation proposal norm estimates. Not a deterministic
certificate of the numerical approximation error.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv
import numpy as np
from scipy.special import roots_legendre
from b8_data import Data,prepare,extension
from direct_actions import focused_sample
from weighted_pilot import equilibrium_loginv
def audit(d,seed,N,order=64,nt=64):
    P=Data(d);z,w=roots_legendre(order);x=np.stack(np.meshgrid(z,z,indexing='ij'),-1).reshape(-1,2);w=np.outer(w,w).ravel()/4
    t,wt=roots_legendre(nt);t=(t+1)/2;wt/=2;r0,_=P.initial_remainder(x)
    xs,ws=focused_sample(P,N,seed+12345);dat,ref=prepare(P,xs);G,F=dat(t);Y=ref(t);R=Y-G
    out=[]
    for a in [0.,.5,1.]:
        ww=w.astype(np.longdouble)*np.exp(a*equilibrium_loginv(x)).astype(np.longdouble)
        rden=den=np.longdouble(0.)
        z0=np.sum(ww*r0*r0)**P.J
        for tt,tww in zip(t,wt):
            q=P.reference_factor(float(tt),x);e,_,_=extension(x,*P.coefficients(float(tt)));r=q-e
            den+=tww*np.sum(ww*q*q)**P.J
            rden+=tww*(np.sum(ww*r*r)**P.J-2*np.exp(-tt)*np.sum(ww*r*r0)**P.J+np.exp(-2*tt)*z0)
        sw=ws*np.exp(a*equilibrium_loginv(xs.reshape(-1,2)).reshape(-1,P.J).sum(1))
        sd=np.sum(sw[:,None]*Y*Y*wt)/N;sr=np.sum(sw[:,None]*R*R*wt)/N
        row=dict(d=d,seed=seed,points=N,alpha=a,quad=order,exact_reference_rms=float(np.sqrt(den)),exact_lift_error=float(np.sqrt(rden/den)),sampled_reference_over_exact=float(np.sqrt(sd/den)),sampled_lift_over_exact=float(np.sqrt(sr/rden)),sampled_lift_error=float(np.sqrt(sr/sd)))
        out.append(row);print(row,flush=True)
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dims',nargs='+',type=int,default=[8,16,32,100]);p.add_argument('--seeds',nargs='+',type=int,default=[42,142]);p.add_argument('--points',type=int,default=4096);p.add_argument('--quad',type=int,default=64);p.add_argument('--output',default='results/norm_audit.csv');a=p.parse_args();rows=[]
    for d in a.dims:
        for s in a.seeds:rows.extend(audit(d,s,a.points,a.quad))
    with open(a.output,'w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
