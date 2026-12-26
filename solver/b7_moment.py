"""Structured graph quadrature for B7's coefficient-aligned masked ridge space.

No exact solution data are used in the shifted solves or temporal residual.
The supplied forcing is factored in the same mask-derivative primitives
to integrate its inner products; this is a structured data assumption.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,csv,time,itertools
from pathlib import Path
import numpy as np
from scipy import linalg as la
from scipy.special import roots_legendre
from scipy.fft import rfft,irfft,next_fast_len
from b7_solver import (B7,RidgeDictionary,select_basis,source_snapshots,
    shifted_blocks,deterministic_ridge_error,exact_norm,sample,rms,spectrum)
from run_combined import strong

def matchings(p,q):
    """Right ordered distinct labels; some may overlap left labels."""
    def rec(labels,used,k):
        if len(labels)==q:
            yield labels,k;return
        for i in range(p):
            if i not in used:yield from rec(labels+[i],used|{i},k)
        yield from rec(labels+[k],used,k+1)
    yield from rec([],set(),p)

def moment_gram(d,n):
    """Discrete midpoint quadrature of conditional Gram masses via FFT.
    G_ab(z) corresponds to integrals of primitive products (M,lap M,Dv M,Dvv M).
    """
    x=-1+(np.arange(n)+.5)*2/n;c=np.sqrt(15/8)
    f=[c*(1-x*x),-2*c*x,np.full(n,-2*c)]
    m=d*(n-1)+1;N=next_fast_len(m)
    K={(p,q):rfft(f[p]*f[q]/n,N) for p in range(3) for q in range(3)}
    powers={j:K[0,0]**(d-j) for j in range(min(d,4)+1)}
    patterns=[[((),1.)],[((2,),1.)],[((1,),1/np.sqrt(d))],[((2,),1/d),((1,1),1/d)]]
    def pair(P,Q):
        ans=np.zeros_like(K[0,0])
        for labels,k in matchings(len(P),len(Q)):
            if k>d:continue
            lp=list(P)+[0]*(k-len(P));rp=[0]*k
            for label,der in zip(labels,Q):rp[label]=der
            term=powers[k].copy()
            for l,r in zip(lp,rp):term*=K[l,r]
            mul=1
            for i in range(k):mul*=d-i
            ans+=mul*term
        return ans
    G=np.empty((m,4,4))
    for a in range(4):
        for b in range(a,4):
            zhat=sum(ca*cb*pair(P,Q) for P,ca in patterns[a] for Q,cb in patterns[b])
            G[:,a,b]=G[:,b,a]=irfft(zhat,N)[:m]
    z=(-d+(d+2*np.arange(m))/n)/np.sqrt(d)
    return z,G

class MomentQuadrature:
    def __init__(self,d,n,drop=1e-12):
        z,G=moment_gram(d,n);self.raw_integrals=G.sum(0)
        sc=np.sqrt(np.maximum(np.diag(self.raw_integrals),1e-300));Gn=G/sc[None,:,None]/sc[None,None,:]
        tr=np.trace(Gn,axis1=1,axis2=2);keep=tr>max(tr.max()*drop,0)
        self.dropped_trace=float(np.sum(np.abs(tr[~keep]))/np.sum(np.abs(tr)))
        self.z=z[keep];vals,vec=np.linalg.eigh(Gn[keep]);self.negative_fraction=float(-np.sum(np.minimum(vals,0))/np.sum(np.maximum(vals,0)))
        root=np.sqrt(np.maximum(vals,0))[:,:,None]*vec.transpose(0,2,1)
        self.R=root*sc[None,None,:];self.n=len(self.z)*4
        self.w=np.full(self.n,float(self.n))
        self.a=1+.4*np.cos(np.pi*self.z);self.ap=-.4*np.pi*np.sin(np.pi*self.z)
    def apply(self,A):
        # A[z,primitive,feature] -> virtual quadrature rows
        return (self.R@A).reshape(self.n,-1)
    def dictionary(self,D):
        z,a,ap=self.z,self.a[:,None],self.ap[:,None]
        H=D.spline(z);Hp=D.spline(z,1);Hpp=D.spline(z,2)
        V=self.R[:,:,0,None]*H[:,None,:]
        L=np.stack([-(a+.3)*Hpp-ap*Hp,-a*H,-2*(a+.3)*Hp-ap*H,-.3*H],axis=1)
        return V.reshape(self.n,-1),self.apply(L)
    def forcing(self,t):
        # Prescribed f, expanded in mask primitives; not reference samples.
        t=np.asarray(t)[None,:];s=self.z[:,None]-.5*t;h=-np.expm1(-t);R=np.exp(-12*s*s);q=-24*s;q2=q*q-24.
        a,ap=self.a[:,None],self.ap[:,None]
        C=np.stack([R*(np.exp(-t)+12*s*h)-h*R*((a+.3)*q2+ap*q),-h*R*a,-h*R*(2*(a+.3)*q+ap),-.3*h*R],axis=1)
        return self.apply(C)

def main():
    p=argparse.ArgumentParser();p.add_argument('--dims',nargs='+',type=int,default=[2,8]);p.add_argument('--nodes',type=int,default=128);p.add_argument('--validation-nodes',type=int,default=512);p.add_argument('--points',type=int,default=8192);p.add_argument('--validation-seed',type=int,default=42);p.add_argument('--spacing',type=float,default=.15);p.add_argument('--degree',type=int,default=7);p.add_argument('--ranks',nargs='+',type=int,default=[16,24,32]);p.add_argument('--rtol',type=float,default=1e-10);p.add_argument('--source-rtol',type=float,default=1e-8);p.add_argument('--graph',type=float,default=.03);p.add_argument('--pt',type=int,default=8);p.add_argument('--slabs',type=int,default=16);p.add_argument('--methods',nargs='+',choices=['full','projected-source','single','repeated','many-single'],default=['full','projected-source','single','repeated','many-single']);p.add_argument('--output',default='moment.csv');args=p.parse_args()
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    z,wt=roots_legendre(100);t=np.r_[0,(z+1)/2,1];wt=np.r_[0,wt/2,0];rows=[]
    for d in args.dims:
        P=B7(d);start=time.perf_counter();Q=MomentQuadrature(d,args.nodes);D=RidgeDictionary(P,args.spacing,args.degree);V0,L0=Q.dictionary(D)
        A,_=select_basis(V0,L0,Q.w,args.graph,args.rtol,D.size,normalize=False)
        V,L=V0@A,L0@A;r0=V.shape[1];S,SC,ts,ss=source_snapshots(Q.forcing,Q.w,args.source_rtol)
        setup=time.perf_counter()-start
        print('d',d,'rows',Q.n,'aux rank',r0,'source rank',S.shape[1],'negative mass',Q.negative_fraction,'dropped',Q.dropped_trace,'setup',setup,flush=True)
        # Independent weighted spatial test cloud; seed affects validation only.
        x,w=sample(d,args.points,args.validation_seed+9999,'operator');Vx,Lx=D.eval(x);F=P.forcing_provider(x);Y=P.reference(x,t);den=rms(Y,w,wt);fnorm=rms(F(t),w,wt)
        Sv=F(ts)@SC;Vv,Lv=Vx@A,Lx@A
        for method in args.methods:
            start=time.perf_counter();defect=first=np.nan
            if method=='full':B=np.eye(r0)
            elif method=='projected-source':B=la.lstsq(V,S,cond=1e-12)[0]
            else:
                mu=.6*np.pi**2*d/4;shifts=mu*np.array([.125,1.,8.]);powers=4 if method=='repeated' else 1
                if method=='many-single':shifts=mu*np.geomspace(.125,8,12)
                B,defs=shifted_blocks(V,L,Q.w,S,Sv,Vv,Lv,shifts,powers)
                arr=np.array([la.norm(ev*np.sqrt(w[:,None]/len(w)))/max(la.norm(rv*np.sqrt(w[:,None]/len(w))),1e-300) for _,ev,_,rv in defs])
                defect=float(arr.max());first=float(arr[::powers].max())
            auxiliary_seconds=time.perf_counter()-start
            for rank in ([r0] if method=='full' else args.ranks):
                st=time.perf_counter();T,_=select_basis(V@B,L@B,Q.w,args.graph,args.rtol,rank);C=A@B@T;VV,LL=V0@C,L0@C
                mn,mr=spectrum(VV,LL,Q.w);r=VV.shape[1]
                Z,DZ,_,_=strong(VV,LL,Q.w,Q.forcing,t,args.pt,args.slabs,np.zeros(r));rec=time.perf_counter()-st
                CZ=C@Z;err,dr=deterministic_ridge_error(D,CZ,t,wt,d,args.validation_nodes);err2,dr2=deterministic_ridge_error(D,CZ,t,wt,d,2*args.validation_nodes)
                pred=Vx@CZ;serr=rms(pred-Y,w,wt)/den;res=rms(Vx@(C@DZ)+Lx@CZ-F(t),w,wt)/fnorm
                # Best projection is a diagnostic, never used for constructing the space.
                sw=np.sqrt(w/len(w));W=Vx@C;co=la.lstsq(W*sw[:,None],Y*sw[:,None],cond=1e-12)[0];proj=rms(W@co-Y,w,wt)/den
                row=dict(d=d,validation_seed=args.validation_seed,method=method,nodes=args.nodes,validation_nodes=args.validation_nodes,quadrature_rows=Q.n,spacing=args.spacing,degree=args.degree,pt=args.pt,slabs=args.slabs,rank_cap=rank,aux_rank=r0,rank=r,source_rank=S.shape[1],relative_rms=serr,deterministic_rms=err2,deterministic_difference=abs(err2-err),sampled_norm=den,deterministic_ref_norm=dr2,projection=proj,validation_residual_relative=res,min_symmetric_eigenvalue=mn,min_real_eigenvalue=mr,coercivity_bound=.6*np.pi**2*d/4,negative_gram_fraction=Q.negative_fraction,dropped_gram_fraction=Q.dropped_trace,max_aux_validation_defect=defect,first_aux_validation_defect=first,setup_seconds=setup,auxiliary_seconds=auxiliary_seconds,recovery_seconds=rec)
                rows.append(row);print(row,flush=True)
                with out.open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
if __name__=='__main__':main()
