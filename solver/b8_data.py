"""Unchanged B8, even dimensions. Boundary-data-only factored Boolean lift.
The Gaussian-state formula is confined to prescribed trace/IC and reference provider.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from scipy.special import roots_legendre,logsumexp
from scipy.stats import qmc
from functools import lru_cache
K=np.array([1.4,.7]);Q=np.array([[.224,.04],[.04,.196]]);S0=np.array([[.12,.04],[.04,.18]])
def mono(x):
    u,v=x.T
    return np.column_stack([np.ones(len(x)),u,v,u*u,u*v,v*v])
FIT=np.array([[0,0],[.5,0],[-.5,0],[0,.5],[0,-.5],[.5,.5]])
FACE_FIT=np.array([[1,0],[-1,0],[0,1],[0,-1],[1,1],[-1,1],[1,-1],[-1,-1]])
class Data:
    def __init__(self,d):
        if d<2 or d%2:raise ValueError('pilot supports even dimensions >=2')
        self.d=d;self.J=d//2;self.m0=np.array([.65,-.5])/np.sqrt(self.J)
        z,w=roots_legendre(48);X=np.stack(np.meshgrid(z,z,indexing='ij'),axis=-1).reshape(-1,2);ww=np.outer(w,w).ravel()/4
        logq,_=self._physical_factor(0,X)
        self.logscale=.5*np.log(np.sum(ww*np.exp(2*logq)))
        self.trace_queries=0
    def _physical_factor(self,t,x):
        m=self.m0*np.exp(-K*t);rates=K[:,None]+K[None,:];E=np.exp(-rates*t)
        S=S0*E+Q*(-np.expm1(-rates*t))/rates;Sp=Q-rates*S;P=np.linalg.inv(S);r=x-m
        logq=-np.log(2*np.pi)-.5*np.linalg.slogdet(S)[1]-.5*np.einsum('ni,ij,nj->n',r,P,r)
        z=r@P
        dl=-.5*np.trace(P@Sp)+z@(-K*m)+.5*np.einsum('ni,ij,nj->n',z,Sp,z)
        return logq,dl
    def trace(self,t,x):
        if np.any(np.abs(x)>1+1e-14) or not np.all(np.any(np.abs(x)==1,axis=1)):
            raise ValueError('trace provider refuses interior query')
        self.trace_queries+=len(x)
        l,dl=self._physical_factor(t,x.reshape(-1,2))
        return (l.reshape(-1,self.J).sum(1)-self.J*self.logscale,dl.reshape(-1,self.J).sum(1))
    def initial(self,x):
        l,_=self._physical_factor(0,x)
        return np.exp(l-self.logscale)
    def reference_factor(self,t,x):
        # independent validation only
        l,_=self._physical_factor(t,x)
        return np.exp(l-self.logscale)
    @lru_cache(maxsize=2048)
    def coefficients(self,t):
        """Face log-density values determine a quadratic per-block log-ratio.
        For J>=2 sample a fixed external face; for J=1 use only face points.
        This representation is only used for the lift/forcing and audit.
        """
        if self.J==1:
            l,dl=self.trace(t,FACE_FIT)
            return np.linalg.lstsq(mono(FACE_FIT),l,rcond=None)[0],np.linalg.lstsq(mono(FACE_FIT),dl,rcond=None)[0]
        X=np.zeros((len(FIT),self.d));X[:,2]=1;X[:,:2]=FIT
        l,dl=self.trace(t,X)
        c=np.linalg.solve(mono(FIT),l-l[0]);ct=np.linalg.solve(mono(FIT),dl-dl[0])
        # log anchor = J*log(q(0)) + log ratio at (1,0)
        c[0]=(l[0]-mono(np.array([[1.,0.]]))[0]@c)/self.J
        ct[0]=(dl[0]-mono(np.array([[1.,0.]]))[0]@ct)/self.J
        return c,ct
    def initial_coef(self):
        # Independent interior initial data, allowed.
        return np.linalg.solve(mono(FIT),np.log(self.initial(FIT)))
    def factors(self,t,x):
        c,ct=self.coefficients(float(t))
        q,qt,Lq=gauss_actions(x,c,ct)
        e,et,Le=extension(x,c,ct)
        return q,qt,Lq,e,et,Le,q-e,qt-et,Lq-Le
    def initial_remainder(self,x):
        q,_,Lq=gauss_actions(x,self.initial_coef(),np.zeros(6));e,_,Le=extension(x,*self.coefficients(0.))
        return q-e,Lq-Le

def gauss_actions(x,c,ct=None,fix={}):
    y=x.copy()
    for i,s in fix.items():y[:,i]=s
    q=np.exp(mono(y)@c);qt=q*(mono(y)@ct) if ct is not None else np.zeros(len(x))
    gradlog=np.column_stack([c[1]+2*c[3]*y[:,0]+c[4]*y[:,1],c[2]+c[4]*y[:,0]+2*c[5]*y[:,1]])
    Hlog=np.broadcast_to(np.array([[2*c[3],c[4]],[c[4],2*c[5]]]),(len(x),2,2)).copy()
    for i in fix:gradlog[:,i]=0;Hlog[:,i,:]=0;Hlog[:,:,i]=0
    grad=q[:,None]*gradlog;H=q[:,None,None]*(Hlog+gradlog[:,:,None]*gradlog[:,None,:])
    L=-.5*np.einsum('ij,nij->n',Q,H)-np.sum(K*x*grad,axis=1)-K.sum()*q
    return q,qt,L

def weighted_face(x,c,ct,fix):
    # w = product_i (1+s*x_i)/2. q(y) fixes specified coordinates.
    y=x.copy();w=np.ones(len(x));dw=np.zeros_like(x);Hw=np.zeros((len(x),2,2))
    for i,s in fix.items():y[:,i]=s;w*=.5*(1+s*x[:,i])
    for i,s in fix.items():
        dw[:,i]=.5*s
        for j,r in fix.items():
            if j!=i:dw[:,i]*=.5*(1+r*x[:,j]);Hw[:,i,j]=.25*s*r
    q,qt,Lq=gauss_actions(x,c,ct,fix)
    gl=np.column_stack([c[1]+2*c[3]*y[:,0]+c[4]*y[:,1],c[2]+c[4]*y[:,0]+2*c[5]*y[:,1]])
    for i in fix:gl[:,i]=0
    L=w*Lq-q*(.5*np.einsum('ij,nij->n',Q,Hw)+np.sum(K*x*dw,axis=1))-q*np.sum((dw@Q)*gl,axis=1)
    return w*q,w*qt,L

def extension(x,c,ct):
    out=np.zeros((3,len(x)))
    for i in range(2):
        for s in (-1,1):out+=np.array(weighted_face(x,c,ct,{i:s}))
    for s in (-1,1):
        for r in (-1,1):out-=np.array(weighted_face(x,c,ct,{0:s,1:r}))
    return tuple(out)

def product_action(f,h):
    """P=prod f, S= sum one h replacement. Input shape (N,J)."""
    P=np.ones(len(f));S=np.zeros(len(f))
    for j in range(f.shape[1]):
        S=S*f[:,j]+P*h[:,j];P=P*f[:,j]
    return P,S

def prepare(P,x):
    J=P.J;y=x.reshape(-1,2);N=len(x)
    r0,Lr0=P.initial_remainder(y)
    R0,H0=product_action(r0.reshape(N,J),(Lr0-r0/J).reshape(N,J))
    def data(t):
        G=[];F=[];ref=[];corr=[]
        for tt in t:
            q,qt,Lq,e,et,Le,r,rt,Lr=P.factors(float(tt),y)
            Qp,Hq=product_action(q.reshape(N,J),(qt+Lq).reshape(N,J))
            Rp,Hr=product_action(r.reshape(N,J),(rt+Lr).reshape(N,J))
            if J==1:
                G.append(e+np.exp(-tt)*R0);F.append(-(et+Le)-np.exp(-tt)*H0)
            else:
                # exact Boolean sum = product(q)-product(r); no interior reference.
                G.append(Qp-Rp+np.exp(-tt)*R0);F.append(-Hq+Hr-np.exp(-tt)*H0)
        return np.array(G).T,np.array(F).T
    def reference(t):
        return np.column_stack([np.prod(P.reference_factor(float(tt),y).reshape(N,J),axis=1) for tt in t])
    return data,reference

def sample(P,n,seed,kind='focused'):
    """Mixture of uniform, broad (q), and concentrated (q^2) boundary-derived
    product block histograms, normalized with exact piecewise-constant densities.
    All likelihood ratios target uniform volume."""
    d,J=P.d,P.J;ng=128;edges=np.linspace(-1,1,ng+1);mid=(edges[:-1]+edges[1:])/2;dx=edges[1]-edges[0]
    X=np.stack(np.meshgrid(mid,mid,indexing='ij'),axis=-1).reshape(-1,2);dens=[];cdf=[]
    for t in np.linspace(0,1,5):
        c,_=P.coefficients(float(t));l=mono(X)@c
        for power in (1,2):
            p=np.exp(power*l-logsumexp(power*l));dens.append(p/dx**2);cdf.append(np.r_[0,np.cumsum(p)])
    U=qmc.Sobol(3*J+1,scramble=True,seed=seed).random_base2(int(np.ceil(np.log2(n))))[:n]
    Kc=1+len(dens);choice=np.minimum((Kc*U[:,0]).astype(int),Kc-1)
    x=2*U[:,1:1+2*J]-1
    for j in range(len(dens)):
        ids=choice==j+1
        for b in range(J):
            ix=np.minimum(np.searchsorted(cdf[j],U[ids,1+3*b],side='right')-1,ng*ng-1)
            x[ids,2*b]=edges[ix//ng]+dx*U[ids,2+3*b]
            x[ids,2*b+1]=edges[ix%ng]+dx*U[ids,3+3*b]
    bins=np.minimum(np.maximum(((x+1)/dx).astype(int),0),ng-1);ix=bins[:,::2]*ng+bins[:,1::2]
    logs=[np.zeros(n)]+[np.sum(np.log(np.maximum(4*f[ix],1e-300)),axis=1) for f in dens]
    return x,np.exp(np.log(Kc)-logsumexp(logs,axis=0))
