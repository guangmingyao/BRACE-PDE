"""Unified operator-adapted boundary-aware residual recovery.
No provider-specific reference is called inside the auxiliary constructors.
The V2 strong/galerkin solvers are copied unchanged. Backend structures and
compression tolerances are explicit, as are the attained ranks.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from dataclasses import dataclass
import time
import numpy as np
from scipy import linalg as la
from scipy.special import roots_legendre
from run_combined import strong,galerkin
from resolvent_study import recover

def rms(Z,w,wt=None):
    Z=np.asarray(Z)
    return float(np.sqrt(np.mean(w*Z**2))) if Z.ndim==1 else float(np.sqrt(np.sum(w[:,None]*Z**2*wt[None,:])/len(w)))

def svd_basis(V,L,w,cap,graph=.03,rtol=1e-10,normalize=True):
    """Graph-weighted SVD with optional per-column equilibration."""
    X=np.vstack([V,graph*L])*np.tile(np.sqrt(w/len(w)),2)[:,None] if graph else V*np.sqrt(w/len(w))[:,None]
    norm=la.norm(X,axis=0);idx=np.flatnonzero(norm>max(norm.max()*1e-12,1e-300))
    if len(idx)==0:raise ValueError('empty candidate span')
    sc=norm[idx] if normalize else np.ones(len(idx));_,s,T=la.svd(X[:,idx]/sc,full_matrices=False)
    r=min(cap,int(np.sum(s>s[0]*rtol)))
    C=np.zeros((V.shape[1],r));C[idx]=T[:r].T/sc[:,None]/s[:r]
    return C

def source_span(S,w,Sv=None,tol=1e-9):
    sw=np.sqrt(w/len(w));_,s,vt=la.svd(S*sw[:,None],full_matrices=False)
    if not len(s) or s[0]<1e-300:raise ValueError('zero auxiliary source')
    k=int(np.sum(s>s[0]*tol));T=vt[:k].T/s[:k]
    return S@T,None if Sv is None else Sv@T,T

def shifted(V,L,w,S,shifts,powers,kind='power',Sv=None,Vv=None,Lv=None,wv=None):
    """Full spatial operator sampled least squares recurrence.
    k=1 solves (L+sigma)q=sigma*h.
    k>1 solves against sigma*q (power) or (L-sigma)q (Cayley).
    Returns coefficient columns and independent diagnostics when available.
    """
    sw=np.sqrt(w/len(w));C=[];tr=[];va=[]
    for sig in shifts:
        A=(L+sig*V)*sw[:,None];sc=np.maximum(la.norm(A,axis=0),1e-300)
        U,s,W=la.svd(A/sc,full_matrices=False);k=s>s[0]*1e-12
        inv=(W[k].T/s[k])@U[:,k].T/sc[:,None]
        R=sig*S;Rv=None if Sv is None else sig*Sv
        for j in range(powers):
            B=inv@(R*sw[:,None]);C.append(B);tr.append(la.norm((A@B-R*sw[:,None]))/max(la.norm(R*sw[:,None]),1e-300))
            if Rv is not None:
                swv=np.sqrt(wv/len(wv));va.append(la.norm(((Lv+sig*Vv)@B-Rv)*swv[:,None])/max(la.norm(Rv*swv[:,None]),1e-300))
                Rv=(sig*Vv if kind=='power' else Lv-sig*Vv)@B
            R=(sig*V if kind=='power' else L-sig*V)@B
    return np.column_stack(C),max(tr),max(va) if va else np.nan

@dataclass
class DataContext:
    name:str
    d:int
    seed:int
    w:np.ndarray
    wv:np.ndarray
    t:np.ndarray
    wt:np.ndarray
    F:object
    Fv:np.ndarray
    Gv:np.ndarray
    initial:np.ndarray
    initial_v:np.ndarray
    reference:object
    ntrain:int
    nval:int
    sampler:str
    true_ref_norm:float=np.nan
    true_lift_relative:float=np.nan

@dataclass
class Candidate:
    name:str
    V:np.ndarray
    L:np.ndarray
    Vv:np.ndarray
    Lv:np.ndarray
    Vb:object
    backend:str
    graph:float=.03
    tol:float=1e-10
    normalize:bool=True
    evaluator:object=None   # optional independently stable transformation
    independent_error:object=None # callback(C,Z), validation only
    meta:object=None

    def transform(self,C):
        if self.evaluator is not None:return self.evaluator(C)
        return self.V@C,self.L@C,self.Vv@C,self.Lv@C,None if self.Vb is None else self.Vb@C

def assess(ctx,candidate,cap,pt,slabs,recovery='strong',steps=2048,grading=1.,max_local=1500):
    start=time.perf_counter()
    C=svd_basis(candidate.V,candidate.L,ctx.w,cap,candidate.graph,candidate.tol,candidate.normalize)
    V,L,Vv,Lv,Vb=candidate.transform(C);r=V.shape[1]
    if r*pt>max_local and recovery=='strong':raise ResourceWarning('local space-time coefficient limit')
    if len(V)<2*r:raise ResourceWarning('insufficient spatial equation rows')
    sw=np.sqrt(ctx.w/len(ctx.w));iv=ctx.initial
    a=la.lstsq(V*sw[:,None],iv*sw,cond=1e-11)[0] if np.any(iv) else np.zeros(r)
    basis_seconds=time.perf_counter()-start;st=time.perf_counter()
    if recovery=='strong':
        if grading!=1.:
            # Same local solver, nonzero initial projection included.
            cuts=np.linspace(0,1,slabs+1)**grading;Z=np.empty((r,len(ctx.t)));DZ=np.empty_like(Z)
            for j in range(slabs):
                left,right=cuts[j:j+2];delta=right-left
                ix=(ctx.t>=left)&((ctx.t<right) if j<slabs-1 else (ctx.t<=right))
                q=np.r_[(ctx.t[ix]-left)/delta,1.]
                z,dz,_,_=strong(V,delta*L,ctx.w,lambda u:delta*ctx.F(left+delta*u),q,pt,1,a)
                Z[:,ix]=z[:,:-1];DZ[:,ix]=dz[:,:-1]/delta;a=z[:,-1]
        else:Z,DZ,_,_=strong(V,L,ctx.w,ctx.F,ctx.t,pt,slabs,a)
    else:Z,DZ,_,_=galerkin(V,L,ctx.w,ctx.F,ctx.t,a,steps)
    rec_seconds=time.perf_counter()-st
    Y=ctx.reference();R=Y-ctx.Gv;den=rms(Y,ctx.wv,ctx.wt);corr=rms(R,ctx.wv,ctx.wt)
    E=Vv@Z-R;res=Vv@DZ+Lv@Z-ctx.Fv
    error=rms(E,ctx.wv,ctx.wt)/max(den,1e-300);rv=rms(res,ctx.wv,ctx.wt)
    pv=la.lstsq(Vv*np.sqrt(ctx.wv/len(ctx.wv))[:,None],R*np.sqrt(ctx.wv/len(ctx.wv))[:,None],cond=1e-11)[0]
    # Galerkin derivative is RHS of projected ODE, not derivative of the
    # linearly interpolated CN trajectory: label this diagnostic accordingly.
    out=dict(benchmark=ctx.name,d=ctx.d,seed=ctx.seed,method=candidate.name,recovery=recovery,backend=candidate.backend,rank_cap=cap,rank=r,raw_candidates=candidate.V.shape[1],points=ctx.ntrain,validation=ctx.nval,assembly_rows=len(V),sampler=ctx.sampler,pt=pt,slabs=slabs,grading=grading,steps=steps if recovery=='galerkin' else 0,relative_rms=error,correction_relative=rms(E,ctx.wv,ctx.wt)/max(corr,1e-300),lift_relative=corr/max(den,1e-300),true_lift_relative=ctx.true_lift_relative,sample_ref_norm=den,true_ref_norm=ctx.true_ref_norm,projection=rms(Vv@pv-R,ctx.wv,ctx.wt)/max(den,1e-300),residual_relative=rv/max(rms(ctx.Fv,ctx.wv,ctx.wt),1e-300) if np.any(ctx.Fv) else np.nan,residual_over_solution=rv/max(den,1e-300),initial_error_relative=rms((Vv@Z)[:,0]-ctx.initial_v,ctx.wv)/max(rms(ctx.initial_v,ctx.wv) if np.any(ctx.initial_v) else den,1e-300),boundary_correction_max=np.max(abs(Vb@Z)) if Vb is not None else np.nan,basis_seconds=basis_seconds,recovery_seconds=rec_seconds,local_unknowns=r*pt if recovery=='strong' else r,status='ok' if np.isfinite(error) and error<1e6 else 'numerical_failure')
    if candidate.independent_error:out.update(candidate.independent_error(C,Z))
    out.update(candidate.meta or {})
    return out

def time_grid(n):
    x,w=roots_legendre(n)
    return np.r_[0.,(x+1)/2,1.],np.r_[0.,w/2,0.]

def faces(d,seed,n=48):
    rng=np.random.default_rng(seed);x=rng.uniform(-1,1,(n,d));x[np.arange(n),rng.integers(0,d,n)]=rng.choice([-1.,1.],n)
    return x
