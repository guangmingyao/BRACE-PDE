"""Higher-quality numerical inverse resolvent actions using a composite
Laplace quadrature of homogeneous block semigroups. No reference snapshots
enter the construction. Independently differentiate polynomials and compare
against shifted operator identity on a held-out cloud.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,time,math
import numpy as np
from scipy import linalg as la
from scipy.special import roots_legendre,logsumexp
from scipy.interpolate import BarycentricInterpolator
from scipy.stats import qmc
from b8_data import Data,prepare,K,Q,mono
from block_auxiliary import Block,values
from weighted_pilot import norm,compress,equilibrium_loginv,weights
from run_combined import strong

def focused_sample(P,n,seed):
    """Include trace/source-remainder-based weighted proposals AND uniform.
    Piecewise-constant densities: likelihood ratios still target uniform volume."""
    ng=96;edges=np.linspace(-1,1,ng+1);mid=(edges[:-1]+edges[1:])/2;dx=edges[1]-edges[0]
    X=np.stack(np.meshgrid(mid,mid,indexing='ij'),-1).reshape(-1,2);dens=[];cdf=[];eq=equilibrium_loginv(X)
    for t in [0.,.25,.5,.75,1.]:
        q,qt,Lq,e,et,Le,r,rt,Lr=P.factors(t,X)
        for f,alpha in [(q,0),(q,1),(r,0),(r,1)]:
            l=2*np.log(np.maximum(abs(f),1e-300))+alpha*eq
            probs=np.exp(l-logsumexp(l));dens.append(probs/dx**2);cdf.append(np.r_[0,np.cumsum(probs)])
    U=qmc.Sobol(3*P.J+1,scramble=True,seed=seed).random_base2(int(np.ceil(np.log2(n))))[:n]
    nc=1+len(dens);choice=np.minimum((nc*U[:,0]).astype(int),nc-1);x=2*U[:,1:1+P.d]-1
    for j in range(len(dens)):
        ids=choice==j+1
        for b in range(P.J):
            ix=np.minimum(np.searchsorted(cdf[j],U[ids,1+3*b],side='right')-1,ng*ng-1)
            x[ids,2*b]=edges[ix//ng]+dx*U[ids,2+3*b]
            x[ids,2*b+1]=edges[ix%ng]+dx*U[ids,3+3*b]
    bins=np.minimum(np.maximum(((x+1)/dx).astype(int),0),ng-1);ix=bins[:,::2]*ng+bins[:,1::2]
    logp=[np.zeros(n)]+[np.sum(np.log(np.maximum(4*f[ix],1e-300)),axis=1) for f in dens]
    return x,np.exp(np.log(nc)-logsumexp(logp,axis=0))

def laplace_nodes(shifts,n,small=1e-5):
    # Split near s=0 and cover tail, for the smallest shift truncate at 40/sigma.
    end=40/min(shifts);b=np.r_[0.,small*2.**np.arange(int(np.ceil(np.log2(end/small)))+1)]
    b=np.unique(np.minimum(b,end));z,w=roots_legendre(n)
    s=np.concatenate([(a+c)/2+(c-a)/2*z for a,c in zip(b[:-1],b[1:])]);wt=np.concatenate([(c-a)/2*w for a,c in zip(b[:-1],b[1:])])
    return s,wt

def source_pairs(P,x,t):
    r0,Lr0=P.initial_remainder(x)
    pairs=[(r0,Lr0-r0/P.J,'initial-source')]
    for tt in t:
        q,qt,Lq,e,et,Le,r,rt,Lr=P.factors(float(tt),x)
        if P.J==1:pairs.append((r0,-et-Le,f'source-{tt:.5g}'))
        else:
            hq=qt+Lq;hr=rt+Lr
            # If exact trace-only product source cancels to roundoff, do not
            # amplify a numerical cancellation into a normalized extra direction.
            if la.norm(hq)>1e-10*max(la.norm(hr),1e-300):pairs.append((q,-hq,f'product-{tt:.5g}'))
            pairs.append((r,hr,f'source-{tt:.5g}'))
    return pairs

def build(P,B,t,shifts,powers,n):
    s,wt=laplace_nodes(shifts,n)
    R=source_pairs(P,B.X,t);nr=len(R);ns=len(s);fs=[];hs=[]
    # All source pairs use the same semigroup quadrature nodes.
    for f,h,_ in R:
        fs.append(B.actions(f,s));hs.append(B.actions(h,s))
    f=np.column_stack(fs);h=np.column_stack(hs)
    C=(B.cheb(f),B.cheb(h),B.cheb(B.L@f),B.cheb(B.L@h))
    # sigma^k/(k-1)! * integral s^(k-1) exp(-sigma*s) exp(-s L) F ds
    A=[]
    for shift in shifts:
        for k in range(1,powers+1):
            q=wt*shift*np.exp(-shift*s)*(shift*s)**(k-1)/math.factorial(k-1)
            A.append(np.kron(np.eye(nr),q[:,None]))
    return C,np.column_stack(A),[r[2] for r in R],ns

def evaluate(P,B,C,A,x,batch=256):
    N=len(x);V=np.empty((N,A.shape[1]));L=np.empty_like(V)
    for j in range(0,N,batch):
        v,l=values(P,B,C,x[j:j+batch],batch);V[j:j+batch]=v@A;L[j:j+batch]=l@A
    return V,L

def raw_sources(P,x,t):
    from b8_data import product_action
    pairs=source_pairs(P,x.reshape(-1,2),t)
    return np.column_stack([product_action(f.reshape(-1,P.J),h.reshape(-1,P.J))[1] for f,h,_ in pairs])

def defects(V,L,F,w,shifts,powers):
    r=F.shape[1];ans=[]
    for i,s in enumerate(shifts):
        rhs=s*F
        for k in range(powers):
            ix=slice((i*powers+k)*r,(i*powers+k+1)*r)
            e=(L[:,ix]+s*V[:,ix]-rhs)*np.sqrt(w[:,None]/len(w));den=la.norm(rhs*np.sqrt(w[:,None]/len(w)))
            ans.append(la.norm(e)/den);rhs=s*V[:,ix]
    return ans

def fit_weights(P,x,w,alpha,F):
    if alpha>=0:return weights(P,x,w,alpha)
    w0=weights(P,x,w,0.);w1=weights(P,x,w,1.)
    # Equalize the integrated source RMS for each of the two norms.
    # Negative alpha encodes mixture strength lambda=-alpha, not rho**(-alpha).
    w0=w0/max(np.sum(w0[:,None]*F*F),1e-300)
    w1=w1/max(np.sum(w1[:,None]*F*F),1e-300)
    wa=w0-alpha*w1
    return wa/wa.max()*len(wa)

def run(d,a):
    st=time.perf_counter();P=Data(d);B=Block(a.degree);x,w=focused_sample(P,a.points,a.seed);xv,wv=focused_sample(P,a.validation,a.seed+12345)
    tsource=(1-np.cos(np.pi*np.arange(a.source_times)/(a.source_times-1)))/2
    shifts=np.array(a.shifts)*max(1.,P.J*max(0.,B.eig.real.min()))
    C,A,labels,nodes=build(P,B,tsource,shifts,max(a.powers),a.laplace_order)
    print('assembled',d,'raw atoms',C[0].shape[1],'directions',A.shape[1],'nodes',nodes,'shifts',shifts,'elapsed',time.perf_counter()-st,flush=True)
    V0,L0=evaluate(P,B,C,A,x);Vv0,Lv0=evaluate(P,B,C,A,xv);print('evaluated',time.perf_counter()-st,flush=True)
    Fraw=raw_sources(P,xv,tsource);de=defects(Vv0,Lv0,Fraw,wv,shifts,max(a.powers));de1=defects(Vv0,Lv0,Fraw,weights(P,xv,wv,1),shifts,max(a.powers))
    print('unweighted defects',de,'weighted defects',de1,flush=True)
    dat,_=prepare(P,x);datv,ref=prepare(P,xv);ts=(1-np.cos(np.pi*np.arange(33)/32))/2;_,F=dat(ts);fi=BarycentricInterpolator(ts,F,axis=1)
    z,wt=roots_legendre(a.validation_time);t=np.r_[0,(z+1)/2,1];wt=np.r_[0,wt/2,0];Gv,Fv=datv(t);Y=ref(t);R=Y-Gv;den=norm(Y,wv,wt);rden=norm(R,wv,wt);ww1=weights(P,xv,wv,1.);den1=norm(Y,ww1,wt)
    rows=[];nr=len(labels);mp=max(a.powers)
    for p in a.powers:
        ix=np.concatenate([np.arange((j*mp)*nr,(j*mp+p)*nr) for j in range(len(shifts))])
        V,L=V0[:,ix],L0[:,ix];VV1,LL1=Vv0[:,ix],Lv0[:,ix]
        for alpha in a.alphas:
            wa=fit_weights(P,x,w,alpha,F);g=a.graph/(1+.05*d)
            for rank in a.ranks:
                T=compress(V,L,wa,rank,1e-11,g,scale=True);VV,LL=V@T,L@T;WW,MM=VV1@T,LL1@T
                av=la.lstsq(WW*np.sqrt(wv/len(wv))[:,None],R*np.sqrt(wv/len(wv))[:,None],cond=1e-11)[0]
                proj=norm(WW@av-R,wv,wt)/den
                for beta in a.betas:
                    t0=time.perf_counter();wb=fit_weights(P,x,w,beta,F)
                    Z,DZ,_,_=strong(VV,LL,wb,fi,t,a.pt,a.slabs,np.zeros(VV.shape[1]))
                    E=WW@Z-R;res=WW@DZ+MM@Z-Fv
                    row=dict(d=d,seed=a.seed,degree=a.degree,nodes=nodes,raw_actions=A.shape[1],source_count=nr,powers=p,alpha=alpha,beta=beta,rank=T.shape[1],relative_rms=norm(E,wv,wt)/den,weighted_rms=norm(E,ww1,wt)/den1,projection=proj,correction_relative=norm(E,wv,wt)/rden,residual_relative=norm(res,wv,wt)/norm(Fv,wv,wt),weighted_residual=norm(res,ww1,wt)/norm(Fv,ww1,wt),max_action_defect=max(de),max_weighted_action_defect=max(de1),setup_seconds=t0-st,fit_seconds=time.perf_counter()-t0)
                    print(row,flush=True);rows.append(row)
    return rows
def main():
    p=argparse.ArgumentParser();p.add_argument('--dims',nargs='+',type=int,default=[8]);p.add_argument('--seed',type=int,default=42);p.add_argument('--degree',type=int,default=24);p.add_argument('--points',type=int,default=2048);p.add_argument('--validation',type=int,default=4096);p.add_argument('--source-times',type=int,default=7);p.add_argument('--laplace-order',type=int,default=4);p.add_argument('--shifts',nargs='+',type=float,default=[1.,8.,64.]);p.add_argument('--powers',nargs='+',type=int,default=[1,4]);p.add_argument('--ranks',nargs='+',type=int,default=[24,48]);p.add_argument('--alphas',nargs='+',type=float,default=[0.,1.]);p.add_argument('--betas',nargs='+',type=float,default=[0.,1.]);p.add_argument('--graph',type=float,default=.05);p.add_argument('--pt',type=int,default=8);p.add_argument('--slabs',type=int,default=32);p.add_argument('--validation-time',type=int,default=64);p.add_argument('--output',default='results/direct.csv');a=p.parse_args();rows=[]
    for d in a.dims:
        rows.extend(run(d,a))
        with open(a.output,'w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
if __name__=='__main__':main()
