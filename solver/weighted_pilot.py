"""Matched weighted sampled study. Reference used for validation only."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,time
import numpy as np
from scipy import linalg as la
from scipy.special import roots_legendre
from scipy.interpolate import BarycentricInterpolator
from b8_data import Data,prepare,sample,K,Q
from block_auxiliary import Block,dictionary,values
from run_combined import strong
from sampled_resolvent import resolvent_blocks

SIG=Q/(K[:,None]+K[None,:])
PREC=np.linalg.inv(SIG)

def equilibrium_loginv(x):
    return .5*np.einsum('ni,ij,nj->n',x,PREC,x)

def weights(P,x,w,alpha):
    # Constant factor shared by all rows has no effect on the LS minimizer.
    logw=np.log(w)+alpha*equilibrium_loginv(x.reshape(-1,2)).reshape(-1,P.J).sum(1)
    return np.exp(logw-logw.max())*len(w)

def norm(X,w,wt):
    return np.sqrt(np.sum(w[:,None]*X**2*wt[None,:])/len(w))

def compress(V,L,w,cap,tol=1e-9,graph=0.05,scale=False):
    X=np.vstack([V,graph*L])*np.tile(np.sqrt(w/len(w)),2)[:,None]
    sc=np.maximum(la.norm(X,axis=0),1e-300) if scale else np.ones(X.shape[1])
    _,s,W=la.svd(X/sc,full_matrices=False);r=min(cap,np.sum(s>s[0]*tol))
    return W[:r].T/sc[:,None]/s[:r]

def run(d,seed,a):
    P=Data(d);B=Block(a.block_degree);x,w=sample(P,a.points,seed);xv,wv=sample(P,a.validation,seed+12345)
    ts=(1-np.cos(np.pi*np.arange(33)/32))/2
    data,_=prepare(P,x);datav,refv=prepare(P,xv);_,F=data(ts)
    fi=BarycentricInterpolator(ts,F,axis=1);z,wt=roots_legendre(a.validation_time);t=np.r_[0,(z+1)/2,1];wt=np.r_[0,wt/2,0]
    Gv,Fv=datav(t);Yv=refv(t);R=Yv-Gv;den=norm(Yv,wv,wt);rden=norm(R,wv,wt)
    wv1=weights(P,xv,wv,1.);den1=norm(Yv,wv1,wt)
    C,_=dictionary(P,B,a.dictionary_times,np.array(a.smoothing))
    V0,L0=values(P,B,C,x);Vv0,Lv0=values(P,B,C,xv)
    shifts=(1+P.J*K.sum()/2)*np.array([1.,4.,16.]);rows=[]
    for alpha in a.alphas:
        wb=weights(P,x,w,alpha);g=a.graph/(1+.05*d)
        T=compress(V0,L0,wb,a.aux_rank,tol=1e-11,graph=g,scale=a.scale_cols);V,L=V0@T,L0@T;Vv,Lv=Vv0@T,Lv0@T
        sw=np.sqrt(wb/len(wb));_,s,W=la.svd(F*sw[:,None],full_matrices=False);r=min(a.source_rank,int(np.sum(s>s[0]*1e-10)))
        seedvals=F@W[:r].T/s[:r]
        for powers in a.powers:
            A,de=resolvent_blocks(V,L,wb,seedvals,shifts,powers,kernel='inverse')
            A=A@compress(V@A,L@A,wb,a.rank,1e-10,g);VV,LL=V@A,L@A;WW,MM=Vv@A,Lv@A
            # Fix the same basis, solve both time residual norms.
            for beta in a.betas:
                st=time.perf_counter();wtfit=weights(P,x,w,beta)
                Z,DZ,_,_=strong(VV,LL,wtfit,fi,t,a.time_degree,a.slabs,np.zeros(VV.shape[1]))
                E=WW@Z-R
                av=la.lstsq(WW*np.sqrt(wv/len(wv))[:,None],R*np.sqrt(wv/len(wv))[:,None],cond=1e-11)[0]
                W1=WW*np.sqrt(wv1/len(wv1))[:,None];L1=MM*np.sqrt(wv1/len(wv1))[:,None];_,ss,Wt=la.svd(W1,full_matrices=False)
                Tl=Wt.T[:,ss>ss[0]*1e-10]/ss[ss>ss[0]*1e-10];H=(W1@Tl).T@(L1@Tl)
                row=dict(d=d,seed=seed,alpha=alpha,beta=beta,powers=powers,rank=VV.shape[1],aux_rank=V.shape[1],source_rank=r,relative_rms=norm(E,wv,wt)/den,weighted_rms=norm(E,wv1,wt)/den1,projection=norm(WW@av-R,wv,wt)/den,correction_relative=norm(E,wv,wt)/rden,residual_relative=norm(WW@DZ+MM@Z-Fv,wv,wt)/norm(Fv,wv,wt),weighted_residual=norm(WW@DZ+MM@Z-Fv,wv1,wt)/norm(Fv,wv1,wt),min_weighted_sym=la.eigvalsh((H+H.T)/2)[0],max_shift_defect=max(de),fit_seconds=time.perf_counter()-st)
                print(row,flush=True);rows.append(row)
    return rows
def main():
    p=argparse.ArgumentParser();p.add_argument('--dims',nargs='+',type=int,default=[8]);p.add_argument('--seeds',nargs='+',type=int,default=[42]);p.add_argument('--points',type=int,default=4096);p.add_argument('--validation',type=int,default=8192);p.add_argument('--rank',type=int,default=32);p.add_argument('--aux-rank',type=int,default=100);p.add_argument('--source-rank',type=int,default=12);p.add_argument('--block-degree',type=int,default=32);p.add_argument('--dictionary-times',type=int,default=19);p.add_argument('--smoothing',type=float,nargs='+',default=[.001,.006,.025,.08,.25]);p.add_argument('--validation-time',type=int,default=64);p.add_argument('--time-degree',type=int,default=8);p.add_argument('--slabs',type=int,default=32);p.add_argument('--alphas',type=float,nargs='+',default=[0,1]);p.add_argument('--betas',type=float,nargs='+',default=[0,1]);p.add_argument('--powers',type=int,nargs='+',default=[1,4]);p.add_argument('--graph',type=float,default=.05);p.add_argument('--scale-cols',action='store_true');p.add_argument('--output',default='results/weighted_pilot.csv');a=p.parse_args();rows=[]
    for d in a.dims:
        for seed in a.seeds:
            rows.extend(run(d,seed,a))
            with open(a.output,'w',newline='') as f:
                wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
if __name__=='__main__':main()
