"""Deterministic repeated-block moments for unchanged B8; weighted/unweighted
controlled studies. All trial and source columns assembled from operator/data.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,time
from itertools import product
from functools import lru_cache
import numpy as np
from scipy import linalg as la
from scipy.special import roots_legendre
from scipy.interpolate import BarycentricInterpolator
from numpy.polynomial.chebyshev import chebvander
from b8_data import Data,prepare,sample,K,Q
from block_auxiliary import Block,dictionary,values
from weighted_pilot import equilibrium_loginv, norm, compress, weights
from run_combined import strong
from sampled_resolvent import resolvent_blocks

@lru_cache(None)
def matchings(p,q,J):
    """Fix ordered marked block positions on left, enumerate overlap of right.
    multiplicity (J)_k for each pattern using k distinct blocks."""
    out=[]
    def rec(labels,used,k):
        if len(labels)==q:
            if k<=J:
                lp=list(range(1,p+1))+[0]*(k-p);rp=[0]*k
                for i,j in enumerate(labels):rp[j]=i+1
                mult=1
                for j in range(k):mult*=J-j
                out.append((tuple(zip(lp,rp)),k,mult))
            return
        for j in range(k):
            if j not in used:rec(labels+[j],used|{j},k)
        if k<J:rec(labels+[k],used|{k},k+1)
    if p<=J:rec([],set(),p)
    return out

def inner(P,A,B,w,precision):
    """A and B = tuple of factor matrices for ordered replacement sum; each
    first factor is unmarked, others are marked individually. Return pair Gram."""
    p,q=len(A)-1,len(B)-1;J=P.J
    if p>J or q>J:return np.zeros((A[0].shape[1],B[0].shape[1]),dtype=precision)
    K0={(i,j):(a*w[:,None]).T@b for i,a in enumerate(A) for j,b in enumerate(B)}
    G=np.zeros_like(K0[0,0])
    for pairs,k,mul in matchings(p,q,J):
        term=K0[0,0]**(J-k)
        for ij in pairs:term*=K0[ij]
        G+=term*mul
    return G

def gram(P,A,B,w,precision=np.float64):
    """Each element in A/B = (signed coefficient vector, tuple of factors).
    Sum product moment identity over all terms."""
    out=np.zeros((len(A[0][0]),len(B[0][0])),dtype=precision)
    for ca,f in A:
        for cb,h in B:
            out+=ca[:,None]*cb[None,:]*inner(P,f,h,w,precision)
    return out

def pivot_root(G,tol=1e-17):
    """Normalize Gram and pivoted Cholesky, using longdouble arithmetic when
    available. Return virtual rows X with X.T X approximating G.
    No eigendecomposition of an ill-conditioned squared design matrix."""
    diag=np.diag(G).copy();sc=np.sqrt(np.maximum(diag,np.finfo(G.dtype).tiny));H=G/sc[:,None]/sc[None,:]
    H=(H+H.T)/2;d=np.diag(H).copy();n=len(d);R=np.zeros((n,n),dtype=G.dtype);rank=0
    for k in range(n):
        i=int(np.argmax(d))
        if d[i]<tol:break
        r=(H[i]-R[:k,i]@R[:k])/np.sqrt(d[i]);R[k]=r;d-=r*r;d[i]=-1;rank=k+1
    reconstructed=R[:rank].T@R[:rank]
    defect=float(np.max(np.abs(H-reconstructed)))
    # Preserve native factor scales only at end.
    return np.asarray(R[:rank]*sc[None,:],dtype=float),defect

def source_terms(P,x,t,dtype):
    J=P.J;r0,Lr0=P.initial_remainder(x);F=[];one=np.ones(len(t),dtype=dtype)
    fac=[P.factors(float(tt),x) for tt in t]
    arr=[np.asarray(np.column_stack([f[i] for f in fac]),dtype=dtype) for i in range(9)]
    q,qt,Lq,e,et,Le,r,rt,Lr=arr
    r0=np.broadcast_to(r0[:,None],r.shape).astype(dtype);Lr0=np.broadcast_to(Lr0[:,None],r.shape).astype(dtype)
    if J==1:
        F.append((-one,(r0,et+Le)))
    else:
        F.append((-one,(q,qt+Lq)))
        F.append((one,(r,rt+Lr)))
    F.append((-np.exp(-np.asarray(t,dtype=dtype)),(r0,Lr0-r0/J)))
    return F

def atoms(P,B,C,x,dtype):
    z=chebvander(x[:,0],B.n)[:,:,None]*chebvander(x[:,1],B.n)[:,None,:]
    f,h,lf,lh=[np.asarray(z.reshape(len(x),-1)@c,dtype=dtype) for c in C]
    one=np.ones(f.shape[1],dtype=dtype)
    return [(one,(f,h))],[(one,(f,lh)),(one,(f,h,lf))] if P.J>1 else [(one,(f,lh))]

def quad(a,alpha):
    z,w=roots_legendre(a);x=np.stack(np.meshgrid(z,z,indexing='ij'),-1).reshape(-1,2);w=np.outer(w,w).ravel()/4
    # 1/rho up to a per-block constant (rho excludes Gaussian normalization).
    w*=np.exp(alpha*equilibrium_loginv(x))
    return x,w

def setup(P,B,C,ts,a,alpha):
    x,w=quad(a.quad,alpha);dt=np.longdouble if a.long else np.float64
    V,L=atoms(P,B,C,x,dt);F=source_terms(P,x,ts,dt);w=w.astype(dt)
    groups=[V,L,F];sizes=[len(A[0][0]) for A in groups];G=np.zeros((sum(sizes),sum(sizes)),dtype=dt);ix=np.r_[0,np.cumsum(sizes)]
    for i in range(3):
        for j in range(i,3):
            g=gram(P,groups[i],groups[j],w,dt)
            G[ix[i]:ix[i+1],ix[j]:ix[j+1]]=g;G[ix[j]:ix[j+1],ix[i]:ix[i+1]]=g.T
    X,defect=pivot_root(G,tol=a.gram_tol);V,L,F=np.split(X,ix[1:-1],axis=1)
    print('moment',P.d,alpha,'virtual rows',len(X),'Gram max normalized defect',defect,flush=True)
    return V,L,F,defect

def run(d,a):
    P=Data(d);B=Block(a.degree);ts=(1-np.cos(np.pi*np.arange(a.source_times)/(a.source_times-1)))/2
    C,_=dictionary(P,B,a.dictionary_times,np.array(a.smoothing));ts0=time.perf_counter()
    x,w=sample(P,a.validation,a.seed+12345);Vv0,Lv0=values(P,B,C,x);dv,rv=prepare(P,x)
    z,wt=roots_legendre(a.validation_time);t=np.r_[0,(z+1)/2,1];wt=np.r_[0,wt/2,0];Gv,Fv=dv(t);Y=rv(t);R=Y-Gv;den=norm(Y,w,wt);rden=norm(R,w,wt);w1=weights(P,x,w,1.);den1=norm(Y,w1,wt)
    moments={alpha:setup(P,B,C,ts,a,alpha) for alpha in set(a.alphas+a.betas+[1.])};rows=[]
    for alpha in a.alphas:
        V0,L0,F,defect=moments[alpha];g=a.graph/(1+.05*d);wm=np.full(len(F),float(len(F)))
        T=compress(V0,L0,wm,a.aux_rank,a.aux_tol,g,scale=True);V,L=V0@T,L0@T
        _,s,W=la.svd(F,full_matrices=False);r=min(a.source_rank,int(np.sum(s>s[0]*a.source_tol)));seedval=F@W[:r].T/s[:r]
        shifts=np.array(a.shifts)*(1+P.J*K.sum()/2)
        for powers in a.powers:
            if powers:
                A,de=resolvent_blocks(V,L,wm,seedval,shifts,powers,kernel='inverse');maxdef=max(de)
            else:A=np.eye(V.shape[1]);maxdef=np.nan
            for rank in a.ranks:
                U=T@A@compress(V@A,L@A,wm,rank,1e-12,g)
                WW,MM=Vv0@U,Lv0@U
                W1,L1=moments[1.][0]@U,moments[1.][1]@U
                _,ss,Wt=la.svd(W1,full_matrices=False);Tl=Wt.T[:,ss>ss[0]*1e-10]/ss[ss>ss[0]*1e-10];H=(W1@Tl).T@(L1@Tl);mineig=la.eigvalsh((H+H.T)/2)[0]
                av=la.lstsq(WW*np.sqrt(w/len(w))[:,None],R*np.sqrt(w/len(w))[:,None],cond=1e-11)[0];proj=norm(WW@av-R,w,wt)/den
                for beta in a.betas:
                    st=time.perf_counter();VV,LL,FF,defb=moments[beta];fi=BarycentricInterpolator(ts,FF,axis=1)
                    Z,DZ,_,_=strong(VV@U,LL@U,np.full(len(FF),float(len(FF))),fi,t,a.pt,a.slabs,np.zeros(U.shape[1]))
                    E=WW@Z-R;res=WW@DZ+MM@Z-Fv
                    row=dict(d=d,seed=a.seed,alpha=alpha,beta=beta,powers=powers,rank=U.shape[1],aux_rank=V.shape[1],raw_rank=V0.shape[1],source_rank=r,relative_rms=norm(E,w,wt)/den,weighted_rms=norm(E,w1,wt)/den1,projection=proj,correction_relative=norm(E,w,wt)/rden,residual_relative=norm(res,w,wt)/norm(Fv,w,wt),weighted_residual=norm(res,w1,wt)/norm(Fv,w1,wt),min_weighted_sym=mineig,max_shift_defect=maxdef,gram_defect=defect,max_gram_defect=max(defect,defb),fit_seconds=time.perf_counter()-st)
                    print(row,flush=True);rows.append(row)
    return rows
def main():
    p=argparse.ArgumentParser();p.add_argument('--dims',nargs='+',type=int,default=[8]);p.add_argument('--seed',type=int,default=42);p.add_argument('--ranks',nargs='+',type=int,default=[32]);p.add_argument('--powers',nargs='+',type=int,default=[1,4]);p.add_argument('--alphas',nargs='+',type=float,default=[0.,1.]);p.add_argument('--betas',nargs='+',type=float,default=[0.,1.]);p.add_argument('--aux-rank',type=int,default=120);p.add_argument('--source-rank',type=int,default=16);p.add_argument('--degree',type=int,default=32);p.add_argument('--dictionary-times',type=int,default=15);p.add_argument('--smoothing',nargs='+',type=float,default=[.001,.006,.025,.08,.25]);p.add_argument('--shifts',nargs='+',type=float,default=[.25,1.,4.,16.]);p.add_argument('--quad',type=int,default=48);p.add_argument('--source-times',type=int,default=33);p.add_argument('--validation',type=int,default=8192);p.add_argument('--validation-time',type=int,default=64);p.add_argument('--pt',type=int,default=8);p.add_argument('--slabs',type=int,default=32);p.add_argument('--graph',type=float,default=.05);p.add_argument('--long',action='store_true');p.add_argument('--gram-tol',type=float,default=1e-14);p.add_argument('--aux-tol',type=float,default=1e-9);p.add_argument('--source-tol',type=float,default=1e-9);p.add_argument('--output',default='results/moment.csv');a=p.parse_args();rows=[]
    for d in a.dims:
        rows.extend(run(d,a))
        with open(a.output,'w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
if __name__=='__main__':main()
