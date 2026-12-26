"""One change to frozen v1: unite direct SI with the existing OA subspace.
The original v1 runner is unchanged. All rank decisions use training values.
"""
from dataclasses import dataclass
import numpy as np
from scipy import linalg as la
from run import pool, orth, compress, source_direct
from legacy_core import traces

SNAPSHOTS=(1-np.cos(np.pi*np.arange(33)/32))/2
SHIFTS=np.geomspace(1,256,8)
UNION_RTOL=1e-8

@dataclass
class Space:
    V: np.ndarray
    L: np.ndarray
    Vv: np.ndarray
    Vb: np.ndarray
    @property
    def rank(self):return self.V.shape[1]
    def transform(self,C):return Space(*(a@C for a in (self.V,self.L,self.Vv,self.Vb)))
    def arrays(self):return self.V,self.L,self.Vv,self.Vb


def source_space(P,x,w,xv,seed,fd_step=2e-5):
    if P.case=='nonsmooth':return None,0,'zero lifted forcing; no SI functions'
    try:
        V,L,Vv,Vb,q=source_direct(P,x,w,xv,seed,SNAPSHOTS,fd_step=fd_step)
    except ValueError as e:
        if str(e) not in ('zero source snapshot span','empty sampled trace nullspace'):raise
        return None,0,str(e)
    V,L,C=orth(V,L,w)
    if V.shape[1]==0:return None,q,'empty SI rank'
    return Space(V,L,Vv@C,Vb@C),q,'sampled trace nullspace, not certified'


def operator_space(P,x,w,xv,seed,degree,rank,Ffun,u0):
    # Verbatim numerical construction of v1 OA, with boundary evaluation added.
    V0,L0=pool(P,x,degree,'sine');Vv0,_=pool(P,xv,degree,'sine')
    V,L,C=orth(V0,L0,w);Vv=Vv0@C
    if V.shape[1]>len(x)//2:raise ResourceWarning(f'insufficient auxiliary spatial sampling: rank={V.shape[1]}, N={len(x)}; require N>=2*rank')
    bb,_=traces(P.d,'sobol',seed+812,16,0)
    Vb=pool(P,bb[:,1:],degree,'sine')[0]@C
    S=Ffun(SNAPSHOTS);q=S.size;sw=np.sqrt(w/len(w));B=la.lstsq(V*sw[:,None],S*sw[:,None],cond=1e-11)[0]
    if P.case=='nonsmooth':
        B=la.lstsq(V*sw[:,None],u0*sw,cond=1e-11)[0][:,None];S=V@B
    if la.norm(B)<1e-13:raise ValueError('zero source snapshot span')
    _,s,U=la.svd(S*sw[:,None],full_matrices=False);keep=s>s[0]*1e-9;S=S@U[keep].T;blocks=[B];naux=0
    for shift in SHIFTS:
        blocks.append(la.lstsq((L+shift*V)*sw[:,None],S*sw[:,None],cond=1e-11)[0]);naux+=S.shape[1]
    B=np.column_stack(blocks);C=compress(V,B,w,rank)
    return Space(V@C,L@C,Vv@C,Vb@C),q,naux


def join_spaces(S,O,w,cap=None,rtol=UNION_RTOL):
    """SI-priority weighted orthogonalization, with an optional total-rank cap.
    All transformations applied consistently to values, operator actions, and traces.
    Directions with relative residual singular value <=rtol are discarded.
    S and O from frozen v1 are each orthonormal in mean weighted training norm.
    """
    if S is None:
        if O is None:raise ValueError('empty combined space')
        k=O.rank if cap is None else min(cap,O.rank)
        return O.transform(np.eye(O.rank)[:,:k]),0,k,np.nan
    k=S.rank if cap is None else min(cap,S.rank)
    S=S.transform(np.eye(S.rank)[:,:k]);sw=np.sqrt(w/len(w))
    if O is None or (cap is not None and k>=cap):return S,k,0,np.nan
    # Reorthogonalize against retained SI space; solve projection robustly.
    B=la.lstsq(S.V*sw[:,None],O.V*sw[:,None],cond=1e-12)[0]
    R=Space(*(a-b@B for a,b in zip(O.arrays(),S.arrays())))
    U,s,vt=la.svd(R.V*sw[:,None],full_matrices=False)
    scale=max(la.norm(O.V*sw[:,None],2),1e-30)
    keep=int(np.sum(s>rtol*scale));keep=keep if cap is None else min(keep,cap-k)
    if keep==0:return S,k,0,np.nan
    T=R.transform(vt[:keep].T/s[:keep])
    H=Space(*(np.column_stack((a,b)) for a,b in zip(S.arrays(),T.arrays())))
    return H,k,keep,float(s[keep-1]/scale)
