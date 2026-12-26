"""Generic sampled shifted-residual backend (does not assume separability of L).
The caller supplies boundary-admissible dictionary values and operator actions.
This also exposes the limitation of repeating resolvents in a poor dictionary.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,csv,time
import numpy as np
from scipy import linalg as la
from scipy.special import roots_legendre
from b6_reference import B6,transport_sample
from resolvent_study import rms,orth_rank
from run_combined import pool,strong

def resolvent_blocks(V,L,w,seed_values,shifts,powers,seed_operator=None,kernel='cayley'):
    """RHS blocks can contain prescribed IC and/or compressed lifted forcing.
    Each shifted auxiliary solution is found by weighted residual least squares.
    Returns dictionary coefficients; recurrence uses actual independently evaluated
    L of previous auxiliary approximation, never reference data.
    """
    sw=np.sqrt(w/len(w));blocks=[];residuals=[]
    for sigma in shifts:
        A=(L+sigma*V)*sw[:,None]
        U,s,vt=la.svd(A,full_matrices=False);keep=s>s[0]*1e-12
        pinv=(vt[keep].T/s[keep])@U[:,keep].T
        rhs=sigma*seed_values
        for j in range(powers):
            c=pinv@(sw[:,None]*rhs)
            residuals.append(la.norm(sw[:,None]*((L+sigma*V)@c-rhs))/max(la.norm(sw[:,None]*rhs),1e-300))
            blocks.append(c)
            rhs=(L-sigma*V)@c if kernel=='cayley' else sigma*V@c
    return np.column_stack(blocks),np.array(residuals)

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);p.add_argument('--dims',type=int,nargs='+',default=[8]);p.add_argument('--points',type=int,default=4096);p.add_argument('--validation',type=int,default=8192);p.add_argument('--degree',type=int,default=7);p.add_argument('--output',default='sampled_controls.csv');args=p.parse_args()
    z,wt=roots_legendre(128);t=np.r_[0,(z+1)/2,1];wt=np.r_[0,wt/2,0];rows=[]
    for d in args.dims:
        P=B6(d);x,w=transport_sample(P,args.points,args.seed);xv,wv=transport_sample(P,args.validation,args.seed+9999)
        G,LG=P.lift_matrix(x,np.array([0.]));Gv,LGv=P.lift_matrix(xv,np.array([0.]));Y=P.exact_matrix(xv,t);den=rms(Y,wv,wt)
        V0,L0=pool(P,x,args.degree,'sine');Vv0,Lv0=pool(P,xv,args.degree,'sine')
        for name in ('g-only','g-plus-sine-repeated'):
            st=time.perf_counter()
            if name=='g-only':
                V,L,Vv,Lv=G,LG,Gv,LGv;defect=np.nan
            else:
                Vaux,Laux=np.hstack([G,V0]),np.hstack([LG,L0]);Vvaux,Lvaux=np.hstack([Gv,Vv0]),np.hstack([LGv,Lv0])
                C,defects=resolvent_blocks(Vaux,Laux,w,G,[2,8,32,128,512,2048],18)
                c0=np.zeros((Vaux.shape[1],1));c0[0,0]=1;C=np.column_stack([c0,C])
                V,L,T,_=orth_rank(Vaux@C,Laux@C,w,1e-11,48,.03);Vv=Vvaux@C@T;Lv=Lvaux@C@T;defect=float(np.max(defects))
            Z,DZ,_,_=strong(V,L,w,lambda tt:np.broadcast_to(-LG,(len(x),len(tt))),t,8,32,np.zeros(V.shape[1]))
            pred=Gv+Vv@Z;sw=np.sqrt(wv/len(xv));a=la.lstsq(Vv*sw[:,None],(Y-Gv)*sw[:,None],cond=1e-12)[0]
            row=dict(d=d,seed=args.seed,method=name,rank=V.shape[1],relative_rms=rms(pred-Y,wv,wt)/den,projection=rms(Vv@a-(Y-Gv),wv,wt)/den,validation_residual_relative=rms(Vv@DZ+Lv@Z+LGv,wv,wt)/rms(LGv[:,0],wv),max_training_resolvent_defect=defect,seconds=time.perf_counter()-st)
            rows.append(row);print(row,flush=True)
            with open(args.output,'w',newline='') as f:
                wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
if __name__=='__main__':main()
