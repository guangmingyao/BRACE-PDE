"""Analytic strong-form features and manufactured data for box Dirichlet problems.
All interior points have 0<t<1 and |x_i|<1. Trace evaluation uses values only.
"""
from dataclasses import dataclass
from itertools import combinations, product, combinations_with_replacement
from math import comb, floor
import numpy as np
from numpy.polynomial.legendre import Legendre
from scipy.stats import qmc
from scipy import linalg as la


def cloud(d, n, sampler, seed):
    if n < 1: return np.empty((0,d+1))
    if sampler == 'sobol':
        z = qmc.Sobol(d+1, scramble=True, seed=seed).random_base2(int(np.ceil(np.log2(n))))[:n]
    elif sampler == 'iid': z = np.random.default_rng(seed).random((n,d+1))
    else: raise ValueError(sampler)
    z = np.clip(z, 1e-14, 1-1e-14)
    z[:,1:] = 2*z[:,1:]-1
    return z


def cartesian(d, n, initial=False, face=None):
    """Tensor cell midpoints; face=(coordinate index, sign)."""
    t = (np.arange(n)+.5)/n
    x = 2*t-1
    axes = [np.array([0.]) if initial else t] + [x]*d
    if face is not None: axes[1+face[0]] = np.array([float(face[1])])
    return np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,d+1)


def traces(d, sampler, seed, nface, ni, grid_n=None):
    if sampler == 'cartesian':
        B=np.vstack([cartesian(d,grid_n,face=(i,s)) for i in range(d) for s in (-1,1)]) if nface else np.empty((0,d+1))
        I=cartesian(d,grid_n,initial=True) if ni else np.empty((0,d+1))
    else:
        parts=[]
        for i in range(d):
            for s in (-1,1):
                if nface:
                    Z=cloud(d,nface,sampler,seed+2*i+(s+1)//2); Z[:,i+1]=s; parts.append(Z)
        B=np.vstack(parts) if parts else np.empty((0,d+1))
        I=cloud(d,ni,sampler,seed+2*d+1); I[:,0]=0
    return B,I


def pair_indices(d): return [(i,i+1) for i in range(0,d-1,2)]


def generic_factors(x,p):
    if not isinstance(p,tuple):
        return 1-x**p,-p*x**(p-1),-p*(p-1)*x**(p-2)
    kind,a=p; y=1-x*x
    if kind=='exp':
        e=np.exp(-a*y); den=-np.expm1(-a)
        return -np.expm1(-a*y)/den,-2*a*x*e/den,-(2*a+4*a*a*x*x)*e/den
    if kind=='rational':
        h=1/a; den=y+h; C=1+h
        return C*y/den,-2*x*C*h/den**2,C*h*(-2/den**2-8*x*x/den**3)
    raise ValueError(kind)

def mask_values(x,p): return np.prod(generic_factors(x,p)[0],axis=1)


def exp_mask_values(x):
    d=x.shape[1]
    return np.prod(-np.expm1(-d*(1-x*x))/(-np.expm1(-d)),axis=1)


def _product_derivatives(factors,first,second,A,b):
    if np.any(factors<=0): raise ValueError('mask derivatives require interior points')
    m=np.prod(factors,axis=1)
    l=first/factors; h=second/factors
    diag=np.diag(A); off=A-np.diag(diag)
    contraction=m*(np.sum(l*(l@off),axis=1)+h@diag)
    grad=m[:,None]*l
    return m,grad,-contraction+grad@b


def exp_mask_derivatives(x,A,b):
    d=x.shape[1]; denom=-np.expm1(-d); ex=np.exp(-d*(1-x*x))/denom
    factors=-np.expm1(-d*(1-x*x))/denom
    return _product_derivatives(factors,-2*d*x*ex,-(2*d+4*d*d*x*x)*ex,A,b)


def mask_derivatives(x,p,A,b):
    """Returns mask, grad, -A:Hess(mask)+b.grad(mask); interior only.
    Ratios use log-derivatives of the product, avoiding a dense Hessian per point.
    """
    return _product_derivatives(*generic_factors(x,p),A,b)


@dataclass
class Problem:
    d: int
    family: str = 'low' # low, reaction, correlated, approximate
    beta: float = 1.
    matched_mask: bool = False
    stress_mask: bool = False
    def __post_init__(self):
        d=self.d
        if self.family=='low' and d!=2: raise ValueError('low is the paper 2D example')
        if self.family=='approximate' and d!=4: raise ValueError('approximate is the 4D test')
        rho=.6 if self.family=='correlated' else 0.
        self.A=(1-rho)*np.eye(d)+rho/d*np.ones((d,d))
        self.b=.1/np.sqrt(d)*(-1.)**np.arange(d) if rho else np.zeros(d)
        self.c=1.
        self.p_trial=2 if self.family in ('low','approximate') else 2*d
        self.p_exact=self.p_trial if self.family in ('low','approximate') or self.matched_mask else (4*d if self.stress_mask else None)
        self.mask_case='exponential' if self.p_exact is None else ('aligned-power' if self.p_exact==self.p_trial else 'mismatched-power')
        self.pairs=pair_indices(d)
    def initial(self,Z):
        x=Z[:,1:]
        if self.family=='approximate': return 1+x.sum(1)/4
        return 1+np.sum(x*x,axis=1)/(1 if self.family=='low' else self.d)
    def _boundary_interaction(self,Z,approx=False):
        """4D polynomial trace term, or its pair-averaged extension."""
        t=Z[:,0]; x=Z[:,1:]; val=np.zeros(len(Z)); lap=np.zeros(len(Z))
        for i,j in self.pairs:
            a=x[:,i]**2; b=x[:,j]**2
            val+=a*b; lap+=2*(a+b)
            if approx:
                val-=(1-a)*(1-b)/len(self.pairs)
                lap+=2*(2-a-b)/len(self.pairs)
        return self.beta*t*val,self.beta*((1+t)*val-t*lap)
    def lift(self,Z,approx=False):
        # Analytic boundary-data extension: additive quadratic/linear formula
        # follows from given g and u0; no manufactured interior u is queried.
        G=np.exp(-Z[:,0])*self.initial(Z)
        if self.family=='approximate': G+=self._boundary_interaction(Z,approx)[0]
        return G
    def lift_op(self,Z,approx=False):
        x=Z[:,1:]; t=Z[:,0]
        if self.family=='approximate': return self._boundary_interaction(Z,approx)[1]
        k=1 if self.family=='low' else self.d
        return np.exp(-t)*(-2*np.trace(self.A)/k+2*(x@self.b)/k)
    def _q(self,x):
        """q, spatial gradient, A:Hessian(q). Analytic trigonometric data."""
        k=np.pi/2; s=np.sin(k*x); c=np.cos(k*x); n,d=x.shape; diag=np.diag(self.A)
        if self.family=='approximate': return np.ones(n),np.zeros_like(x),np.zeros(n)
        if self.family=='low':
            q=s[:,0]*c[:,1]; g=np.column_stack((k*c[:,0]*c[:,1],-k*s[:,0]*s[:,1])); H=-k*k*(diag[0]+diag[1])*q-2*self.A[0,1]*k*k*c[:,0]*s[:,1]
            return q,g,H
        q=s.sum(1)/np.sqrt(d); g=k*c/np.sqrt(d); H=-k*k*(s@diag)/np.sqrt(d)
        if self.beta and self.pairs:
            fac=self.beta/np.sqrt(len(self.pairs))
            for i,j in self.pairs:
                v=c[:,i]*s[:,j]
                q+=fac*v; g[:,i]-=fac*k*s[:,i]*s[:,j]; g[:,j]+=fac*k*c[:,i]*c[:,j]
                H+=fac*(-k*k*(diag[i]+diag[j])*v-2*self.A[i,j]*k*k*s[:,i]*c[:,j])
        return q,g,H
    def exact(self,Z):
        t=Z[:,0]; x=Z[:,1:]; rate=-1 if self.family=='approximate' else .3
        return self.lift(Z)+t*np.exp(rate*t)*(exp_mask_values(x) if self.p_exact is None else mask_values(x,self.p_exact))*self._q(x)[0]
    def forcing(self,Z):
        t=Z[:,0]; x=Z[:,1:]; rate=-1 if self.family=='approximate' else .3
        tau=t*np.exp(rate*t); dt=(1+rate*t)*np.exp(rate*t)
        m,g,sm=exp_mask_derivatives(x,self.A,self.b) if self.p_exact is None else mask_derivatives(x,self.p_exact,self.A,self.b)
        q,dq,Hq=self._q(x)
        spatial=m*(-Hq+dq@self.b)+sm*q-2*np.sum((g@self.A)*dq,axis=1)
        return self.lift_op(Z)+(dt+self.c*tau)*m*q+tau*spatial
    def trace(self,Z): return self.lift(Z) # used only on parabolic boundary


def spatial_count(d,p,kind):
    if kind=='full': return comb(d+p,p)
    if kind=='additive': return 1+d*p
    if kind=='pair': return 1+d*p+len(pair_indices(d))*p*(p-1)//2
    if kind=='allpair': return 1+d*p+comb(d,2)*p*(p-1)//2
    raise ValueError(kind)


def spatial_terms(d,p,kind):
    """Sparse multi-indices; pairs are fixed by coordinate ordering, not by fitting u."""
    terms=[()]
    terms.extend(((i,k),) for i in range(d) for k in range(1,p+1))
    if kind in ('pair','allpair'):
        pairs=pair_indices(d) if kind=='pair' else list(combinations(range(d),2))
        terms.extend(((i,k),(j,l)) for i,j in pairs for k in range(1,p) for l in range(1,p-k+1))
    elif kind=='full':
        for degree in range(2,p+1):
            for ix in combinations_with_replacement(range(d),degree):
                ids,counts=np.unique(ix,return_counts=True)
                if len(ids)>1: terms.append(tuple(zip(ids.tolist(),counts.tolist())))
    elif kind!='additive': raise ValueError(kind)
    assert len(terms)==spatial_count(d,p,kind)
    return terms


class Dictionary:
    def __init__(self,problem,kind,pt,ps,centers=0,seed=42,mask_power=None):
        self.problem=problem; self.kind=kind; self.pt=pt; self.ps=ps
        self.mask_power=problem.p_trial if mask_power is None else mask_power
        self.centers=cloud(problem.d,centers,'sobol',seed+733) if kind=='phs' else None
        self.terms=None if kind=='phs' else spatial_terms(problem.d,ps,kind)
        self.M=centers if kind=='phs' else len(self.terms)*(pt+1)
    def _raw(self,Z,mode,operator):
        """Mode raw, temporal, masked. Returns values and D values (if requested)."""
        P=self.problem; A=P.A; b=P.b; t=Z[:,0]; x=Z[:,1:]; n=len(Z)
        if self.kind=='phs':
            # physical time scaling =2, spatial scaling=1. Chunked caller bounds memory.
            q=Z[:,None,:]-self.centers[None,:,:]; q[:,:,0]*=2
            r=np.linalg.norm(q,axis=2); V=r**3
            if operator:
                qx=q[:,:,1:]; qa=np.einsum('nmi,ij,nmj->nm',qx,A,qx,optimize=True)
                inv=np.divide(1,r,out=np.zeros_like(r),where=r>0)
                dt=6*q[:,:,0]*r
                L=dt-3*(r*np.trace(A)+qa*inv)+3*r*(qx@b)+P.c*V
            if mode=='raw': return V,L if operator else None
            if mode=='temporal': return t[:,None]*V,(t[:,None]*L+V) if operator else None
            m=mask_values(x,self.mask_power)
            if not operator: return (t*m)[:,None]*V,None
            m,g,sm=mask_derivatives(x,self.mask_power,A,b)
            cross=3*r*np.einsum('ni,nmi->nm',g@A,qx)
            return (t*m)[:,None]*V,(t*m)[:,None]*L+(m+t*sm)[:,None]*V-2*t[:,None]*cross
        # Polynomial dictionary, separable time/space, sparse active coordinates.
        tv=np.column_stack([Legendre.basis(k)(2*t-1) for k in range(self.pt+1)])
        if operator: td=np.column_stack([2*Legendre.basis(k).deriv()(2*t-1) for k in range(self.pt+1)])
        if mode!='raw':
            if operator: td=tv+t[:,None]*td
            tv=t[:,None]*tv
        vals=np.stack([Legendre.basis(k)(x) for k in range(self.ps+1)],axis=2)
        if operator:
            der=np.stack([Legendre.basis(k).deriv()(x) for k in range(self.ps+1)],axis=2)
            sec=np.stack([Legendre.basis(k).deriv(2)(x) for k in range(self.ps+1)],axis=2)
        if mode=='masked':
            if operator: mask,gm,sm=mask_derivatives(x,self.mask_power,A,b); ag=gm@A
            else: mask=mask_values(x,self.mask_power)
        X=np.empty((n,len(self.terms))); S=np.empty_like(X) if operator else None
        for j,term in enumerate(self.terms):
            factors=[vals[:,i,k] for i,k in term]
            def prod_except(excluded):
                a=np.ones(n)
                for l,f in enumerate(factors):
                    if l not in excluded: a*=f
                return a
            v=prod_except(()); X[:,j]=v if mode!='masked' else mask*v
            if not operator: continue
            s=np.zeros(n); cross=np.zeros(n)
            for h,(i,k) in enumerate(term):
                rest=prod_except((h,)); g=rest*der[:,i,k]
                s+=b[i]*g-A[i,i]*rest*sec[:,i,k]
                if mode=='masked': cross+=ag[:,i]*g
                for l in range(h):
                    i2,k2=term[l]; s-=2*A[i,i2]*prod_except((h,l))*der[:,i,k]*der[:,i2,k2]
            S[:,j]=s if mode!='masked' else mask*s+sm*v-2*cross
        V=(X[:,:,None]*tv[:,None,:]).reshape(n,self.M)
        L=((S[:,:,None]*tv[:,None,:]+X[:,:,None]*(td+P.c*tv)[:,None,:]).reshape(n,self.M)) if operator else None
        return V,L
    def design(self,Z,mode,operator=True):
        # Direct enriched is a stronger baseline with the identical constrained
        # features plus raw features. M is doubled, recorded explicitly.
        chunk=max(16,min(1024,250000//max(self.M,1), 2000000//max(1,self.M*(self.problem.d+1)) if self.kind=='phs' else 1024))
        vs=[]; ls=[]
        for start in range(0,len(Z),chunk):
            Q=Z[start:start+chunk]
            if mode=='enriched':
                a,b=self._raw(Q,'raw',operator); c,d=self._raw(Q,'masked',operator); V=np.hstack((a,c)); L=np.hstack((b,d)) if operator else None
            else: V,L=self._raw(Q,mode,operator)
            vs.append(V)
            if operator: ls.append(L)
        M=self.M*(2 if mode=='enriched' else 1)
        return np.vstack(vs) if vs else np.empty((0,M)), (np.vstack(ls) if ls else np.empty((0,M))) if operator else None


METHODS={
 'direct':('zero','raw',True,True,'penalty'),
 'direct-equality':('zero','raw',True,True,'equality'),
 'direct-equality-subset':('zero','raw',True,True,'equality-subset'),
 'direct-enriched':('zero','enriched',True,True,'penalty'),
 'initial':('initial','temporal',True,False,'penalty'),
 'lift-unmasked':('exact','raw',True,True,'penalty'),
 'lift-unmasked-equality':('exact','raw',True,True,'equality'),
 'ba-exact':('exact','masked',False,False,'penalty'),
 'ba-approx':('approx','masked',False,False,'penalty'),
 'lift-only':('exact',None,False,False,'none'),
 'approx-only':('approx',None,False,False,'none'),
}


def offset(P,Z,kind,operator=False):
    if kind=='zero': return np.zeros(len(Z))
    if kind=='initial':
        if not operator: return P.initial(Z)
        # Time-independent u0; D u0 = c*u0 - A:Hess + b.grad.
        if P.family=='approximate': return P.c*P.initial(Z)+P.b.sum()/4
        k=1 if P.family=='low' else P.d
        return P.c*P.initial(Z)-2*np.trace(P.A)/k+2*(Z[:,1:]@P.b)/k
    return P.lift_op(Z,kind=='approx') if operator else P.lift(Z,kind=='approx')


def scaled_lstsq(L,y):
    scale=np.maximum(np.linalg.norm(L,axis=0),1e-14)
    a,_,rank,s=la.lstsq(L/scale,y,cond=1e-12,lapack_driver='gelsd')
    cond=float(s[0]/s[-1]) if len(s) and s[-1]>0 and rank==L.shape[1] else float('inf')
    return a/scale,int(rank),cond


def fit(P,D,method,Z,B,I,TZ,TB,TI,penalties):
    off,mode,useB,useI,solver=METHODS[method]
    f=P.forcing(Z); rhs=f-offset(P,Z,off,True)
    scale_f=max(np.sqrt(np.mean(f*f)),1e-12)
    # Shared physical-data scaling, not chosen using exact interior solution.
    g0=P.trace(TI); gb=P.trace(TB)
    scale_u=max(np.sqrt(.5*(np.mean(g0*g0)+np.mean(gb*gb))),1e-12)
    if mode is None: return None,dict(rank=0,condition=None,lambda_B=None,lambda_I=None,tuning_scores=None,fit_rows=0,scale_f=scale_f,scale_u=scale_u)
    _,L=D.design(Z,mode); L=L/(np.sqrt(len(Z))*scale_f); y=rhs/(np.sqrt(len(Z))*scale_f)
    blocks=[]; targets=[]
    for Q,use in [(B,useB),(I,useI)]:
        if use:
            if not len(Q): raise ValueError('Missing trace fitting points')
            V,_=D.design(Q,mode,False); blocks.append(V/(np.sqrt(len(Q))*scale_u)); targets.append((P.trace(Q)-offset(P,Q,off))/(np.sqrt(len(Q))*scale_u))
    if solver in ('equality','equality-subset'):
        # Full or explicitly predeclared finite subset of trace rows.
        # Inconsistent equality systems are not silently relaxed.
        C=np.vstack(blocks); g=np.concatenate(targets)
        allocated_trace_rows=len(C)
        if solver=='equality-subset':
            # Evenly spaced row indices of each face-balanced input block;
            # this is not chosen by comparing with the exact solution.
            quota=max(1,D.M//3); indices=[]; start=0
            for block in blocks:
                count=min(len(block),max(1,round(quota*len(block)/allocated_trace_rows)))
                indices.extend(start+np.linspace(0,len(block)-1,count,dtype=int)); start+=len(block)
            C=C[indices]; g=g[indices]
            # Rescale selected rows per block is unnecessary for exact constraints.

        scale=np.maximum(np.sqrt(np.sum(L*L,axis=0)+np.sum(C*C,axis=0)),1e-14)
        C=C/scale; Ls=L/scale
        a0,_,rankC,_=la.lstsq(C,g,cond=1e-12)
        defect=np.linalg.norm(C@a0-g)
        if defect>1e-9*(1+np.linalg.norm(g)): raise ValueError(f'inconsistent sampled trace constraints: scaled defect={defect:.3e}')
        _,sC,Vh=la.svd(C,full_matrices=C.shape[0]<C.shape[1]); rC=int(np.sum(sC>sC[0]*1e-12)) if len(sC) and sC[0]>0 else 0
        Q=Vh[rC:].T
        if Q.shape[1]:
            v,rank,cond=scaled_lstsq(Ls@Q,y-Ls@a0); a=(a0+Q@v)/scale
        else: a=a0/scale; rank=0; cond=None
        return a,dict(rank=int(rank+rankC),condition=cond,lambda_B=None,lambda_I=None,tuning_scores=None,fit_rows=len(Z)+len(C),trace_rank=int(rankC),trace_defect=float(defect),allocated_trace_rows=allocated_trace_rows,equality_rows=len(C),scale_f=scale_f,scale_u=scale_u)
    if not blocks:
        a,rank,cond=scaled_lstsq(L,y)
        return a,dict(rank=rank,condition=cond,lambda_B=None,lambda_I=None,tuning_scores=None,fit_rows=len(Z),scale_f=scale_f,scale_u=scale_u)
    # Same scalar penalty multiplies both normalized trace blocks. Selection
    # uses ONLY held-out PDE forcing and trace data, never exact interior u.
    _,Lt=D.design(TZ,mode); yt=P.forcing(TZ)-offset(P,TZ,off,True)
    Vb,_=D.design(TB,mode,False); Vi,_=D.design(TI,mode,False)
    yb=gb-offset(P,TB,off); yi=g0-offset(P,TI,off)
    best=None; scores={}
    for lam in penalties:
        Lall=np.vstack([L]+[np.sqrt(lam)*C for C in blocks]); yall=np.concatenate([y]+[np.sqrt(lam)*g for g in targets])
        a,rank,cond=scaled_lstsq(Lall,yall)
        score=np.mean((Lt@a-yt)**2)/scale_f**2+(np.mean((Vb@a-yb)**2)+np.mean((Vi@a-yi)**2))/scale_u**2
        scores[str(lam)]=float(score)
        if best is None or score<best[0]: best=(score,a,rank,cond,lam)
    _,a,rank,cond,lam=best
    return a,dict(rank=rank,condition=cond,lambda_B=lam if useB else None,lambda_I=lam if useI else None,tuning_scores=scores,fit_rows=len(Z)+sum(len(v) for v in blocks),scale_f=scale_f,scale_u=scale_u)


def evaluate(P,D,method,a,Z,operator=False):
    off,mode,*_=METHODS[method]
    if a is None: return offset(P,Z,off,operator)
    # Bound validation design memory by accumulating prediction in chunks.
    chunks=[]
    for start in range(0,len(Z),256):
        Q=Z[start:start+256]; V,L=D.design(Q,mode,operator)
        chunks.append(offset(P,Q,off,operator)+(L if operator else V)@a)
    return np.concatenate(chunks) if chunks else np.empty(0)
