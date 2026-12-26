"""Numerical 2D Dirichlet block action and tensorized lifted-source dictionary."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from scipy import linalg as la
from scipy.fft import dct
from numpy.polynomial.chebyshev import chebvander
from b8_data import K,Q,extension

class Block:
    def __init__(self,n):
        self.n=n;self.x=np.cos(np.pi*np.arange(n+1)/n)
        x=self.x;c=(-1.)**np.arange(n+1);c[[0,-1]]*=2;dx=x[:,None]-x[None,:]
        D=np.divide(c[:,None]/c[None,:],dx,out=np.zeros_like(dx),where=dx!=0);D-=np.diag(D.sum(1));self.D=D;self.D2=D@D
        self.X=np.stack(np.meshgrid(x,x,indexing='ij'),axis=-1).reshape(-1,2)
        I=np.eye(n+1);D1=np.kron(D,I);D2=np.kron(I,D)
        L=-.5*Q[0,0]*np.kron(D@D,I)-.5*Q[1,1]*np.kron(I,D@D)-Q[0,1]*np.kron(D,D)-K[0]*self.X[:,0,None]*D1-K[1]*self.X[:,1,None]*D2-K.sum()*np.eye(len(self.X))
        self.L=L;self.ii=np.flatnonzero(np.all(np.abs(self.X)<1-1e-13,axis=1))
        self.Li=L[self.ii][:,self.ii];self.eig,U=la.eig(self.Li);self.U=U;self.Ui=la.inv(U)
        self.eigcond=float(la.norm(U,1)*la.norm(self.Ui,1))
    def actions(self,f,times):
        a=self.Ui@f[self.ii];out=[]
        for t in times:
            y=np.zeros(len(self.X));v=self.U@(np.exp(-t*self.eig)*a);y[self.ii]=v.real
            out.append(y)
        return np.column_stack(out)
    def cheb(self,Y):
        n=self.n;y=Y.reshape(n+1,n+1,-1);C=dct(dct(y,type=1,axis=0),type=1,axis=1)/(n*n)
        C[[0,-1],:]*=.5;C[:,[0,-1]]*=.5
        return C.reshape((n+1)**2,-1)

def dictionary(P,B,nt,ss):
    """Columns = actual numerically smoothed lifted-source factors S[f,h].
    No reference shape is inserted. For J=1 the source is E-based directly.
    """
    grid=B.X;fs=[];hs=[];labels=[]
    r0,Lr0=P.initial_remainder(grid)
    # the known, homogeneous initial-data remainder, and its operator action
    fs.append(r0[:,None]);hs.append(r0[:,None]/P.J);labels.append('initial remainder')
    def push(f,h,label):
        fs.append(B.actions(f,ss));hs.append(B.actions(h,ss));labels.extend([label+f', s={s:.5g}' for s in ss])
    push(r0,Lr0-r0/P.J,'initial lift source')
    for t in np.linspace(0,1,nt):
        q,qt,Lq,e,et,Le,r,rt,Lr=P.factors(float(t),grid)
        if P.J==1:
            # S[f,h]=h when J=1, so the f component is not used.
            push(r0,et+Le,f'boundary source {t:.4g}')
        else:
            # q-term usually cancels for this Gaussian data. Drop only by
            # measured lifted source factor norm, not by reference identity.
            hq=qt+Lq;hr=rt+Lr
            if la.norm(hq)>1e-10*max(la.norm(hr),1e-300):
                push(q,hq,f'boundary product source {t:.4g}')
            push(r,hr,f'boundary remainder source {t:.4g}')
    f=np.column_stack(fs);h=np.column_stack(hs)
    return (B.cheb(f),B.cheb(h),B.cheb(B.L@f),B.cheb(B.L@h)),labels

def values(P,B,C,x,batch=2048):
    """S[f,h] and independently differentiated L S[f,h].
    Products evaluated by recurrence, no division even at faces."""
    n=B.n;N=len(x);r=C[0].shape[1];V=np.empty((N,r));L=np.empty_like(V);Cat=np.column_stack(C)
    for start in range(0,N,batch):
        xx=x[start:start+batch];M=len(xx);prod=np.ones((M,r));S=np.zeros_like(prod);LP=np.zeros_like(prod);LS=np.zeros_like(prod)
        for j in range(P.J):
            T=chebvander(xx[:,2*j],n)[:,:,None]*chebvander(xx[:,2*j+1],n)[:,None,:]
            f,h,lf,lh=np.split(T.reshape(M,-1)@Cat,4,axis=1)
            LS=LS*f+S*lf+LP*h+prod*lh
            S=S*f+prod*h;LP=LP*f+prod*lf;prod*=f
        # initial direction was S[r0,r0/J]=prod(r0), all homogeneous traces.
        V[start:start+M]=S;L[start:start+M]=LS
    return V,L
