"""Frozen PDE suite v1. Domain (-1,1)^d, T=1, normalized Lebesgue measure.
Data provider exposes initial, boundary, lift, source and reference separately.
All modal coefficients are used only inside provider. No eigenmode metadata to solvers.
"""
import numpy as np
from scipy.stats import qmc
from scipy.special import roots_legendre
PI=np.pi
CASES=('heat','reaction','correlated','nonseparable','nonsmooth')

def sample(d,n,seed,kind='mixture'):
    if kind=='cartesian':
        m=max(1,round(n**(1/d))); n=m**d
        if n>2**18:raise ValueError('Cartesian spatial grid exceeds 262144 points')
        x=np.stack(np.meshgrid(*([2*(np.arange(m)+.5)/m-1]*d),indexing='ij'),-1).reshape(-1,d)
        return x,np.ones(n)
    def sob(n,seed):return qmc.Sobol(d,scramble=True,seed=seed).random_base2(int(np.ceil(np.log2(max(1,n)))))[:n]
    if kind=='iid':return 2*np.random.default_rng(seed).random((n,d))-1,np.ones(n)
    if kind=='sobol':return 2*sob(n,seed)-1,np.ones(n)
    assert n%2==0
    y=sob(n//2,seed+17);lo=np.zeros_like(y);hi=np.ones_like(y)
    for _ in range(42):
        mid=(lo+hi)/2;v=mid-np.sin(2*PI*mid)/(2*PI);lo=np.where(v<y,mid,lo);hi=np.where(v>=y,mid,hi)
    x=np.vstack([2*sob(n//2,seed)-1,lo+hi-1]);q=np.prod(2*np.cos(PI*x/2)**2,axis=1)
    return x,2/(1+q)

def spatial_modes(x,modes,A,b,c):
    """Physical values and L action, including mixed derivatives. Safe on faces."""
    n,d=x.shape;V=np.empty((n,len(modes)));L=np.empty_like(V)
    diag=np.diag(A);off=A-np.diag(diag);theta=PI*(x+1)/2
    for j,mode in enumerate(modes):
        k=np.ones(d); 
        for i,h in mode:k[i]=h
        z=theta*k; s=np.sqrt(2)*np.sin(z); ds=np.sqrt(2)*np.cos(z)*(PI*k/2)
        # Fast interior evaluation; division only away from zeros; fallback on faces/nodes.
        good=np.min(np.abs(s),axis=1)>1e-11;v=np.prod(s,axis=1); l=(c+np.dot(diag,(PI*k/2)**2))*v
        if np.any(good) and (np.any(b) or np.any(off)):
            a=ds[good]/s[good];l[good]+=v[good]*(a@b-np.sum(a*(a@off),axis=1))
        if np.any(~good) and (np.any(b) or np.any(off)):
            S=s[~good];D=ds[~good];extra=np.zeros(len(S))
            for i in range(d):
                if b[i]:extra+=b[i]*D[:,i]*np.prod(np.delete(S,i,axis=1),axis=1)
                for h in range(i):
                    if A[i,h]:extra-=2*A[i,h]*D[:,i]*D[:,h]*np.prod(np.delete(S,[i,h],axis=1),axis=1)
            l[~good]+=extra
        V[:,j]=v;L[:,j]=l
    return V,L

class PDE:
    def __init__(self,d,case):
        self.d=d;self.case=case;self.family=case; self.p_trial=max(2,2*d); self.b=np.zeros(d)
        a=np.linspace(.5,1.5,d);a/=a.sum();self.A=np.diag(a);self.c=0. if case in ('heat','nonsmooth') else 1.
        if case=='correlated':
            v=(-1.)**np.arange(d)/np.sqrt(d); self.A=np.diag(.45+.45*(np.arange(d)+.5)/d)+.45*np.outer(v,v); self.b=.15*np.cos(np.arange(d)+1)/np.sqrt(d)
        rng=np.random.default_rng(20261214+d); modes=[()]
        for i in range(d):
            for k in (2,4,6,8):modes.append(((i,k),))
        for i in range(0,d-1,2):modes.append(((i,2),(i+1,3)))
        if case=='nonseparable':
            for i in range(max(0,d-2)):modes.append(((i,2),(i+1,3),(i+2,2)))
        if case=='nonsmooth':modes=[()]+[((0,k),) for k in range(3,256,2)]
        self._modes=modes;self._coef=rng.normal(size=len(modes));self._coef[0]=2;self._coef/=np.linalg.norm(self._coef)
        if case=='nonsmooth':
            k=np.arange(1,256,2);self._coef=8*np.sin(k*PI/2)/(np.sqrt(2)*PI**2*k*k) # tent 1-|x_1|, normalized sine convention
        self._lambda=np.array([self.c+np.sum(np.diag(self.A)*(PI/2)**2)+sum(self.A[i,i]*(PI/2)**2*(k*k-1) for i,k in m) for m in modes])
        # Forcing uses independent temporal profiles; nonseparable test has many distinct temporal scales.
        self._omega=(np.arange(len(modes))%16+1)*2*PI
        self._amp=.3*self._coef
    def _sp(self,x):
        # Cache at most two immutable input arrays within a single method run.
        cache=getattr(self,'_cache',[])
        for old,value in cache:
            if old is x:return value
        value=spatial_modes(x,self._modes,self.A,self.b,self.c);self._cache=([(x,value)]+cache)[:2];return value
    def initial_x(self,x):
        if self.case=='correlated':return 1+np.mean(x*x,axis=1)
        if self.case=='nonseparable':return np.zeros(len(x))
        if self.case=='nonsmooth':return (1-np.abs(x[:,0]))*np.prod(np.sqrt(2)*np.cos(PI*x[:,1:]/2),axis=1)
        return self._sp(x)[0]@self._coef
    def initial(self,z):return self.initial_x(z[:,1:])
    def boundary(self,z):return np.exp(-z[:,0])*(1+np.mean(z[:,1:]**2,axis=1)) if self.case=='correlated' else np.zeros(len(z))
    def trace(self,z):return np.where(z[:,0]==0,self.initial(z),self.boundary(z))
    def lift_matrix(self,x,t):
        t=np.asarray(t);n=len(x)
        if self.case=='correlated':
            g=1+np.mean(x*x,axis=1);lg=self.c*g-2*np.trace(self.A)/self.d+2*x@self.b/self.d
            e=np.exp(-t);return g[:,None]*e,(lg-g)[:,None]*e
        if self.case in ('nonseparable','nonsmooth'):return np.zeros((n,len(t))),np.zeros((n,len(t)))
        V,L=self._sp(x);return np.repeat((V@self._coef)[:,None],len(t),1),np.repeat((L@self._coef)[:,None],len(t),1)
    def forcing_matrix(self,x,t):
        t=np.asarray(t);n=len(x)
        if self.case in ('heat','nonsmooth'):return np.zeros((n,len(t)))
        V,L=self._sp(x)
        if self.case=='reaction':return V@(self._amp[:,None]*np.sin(self._omega[:,None]*t))
        if self.case=='correlated':
            # two temporal components, with different spatial structures, and genuine mixed derivatives
            r=np.where(np.arange(len(self._coef))%2==0,.3,-.4)[:,None];tau=t*np.exp(r*t);dt=(1+r*t)*np.exp(r*t)
        else:
            # 16 independent time profiles, spatial coupling (triple terms when d>=3)
            o=self._omega[:,None];tau=np.sin(o*t);dt=o*np.cos(o*t)
        return self.lift_matrix(x,t)[1]+V@(self._coef[:,None]*dt)+L@(self._coef[:,None]*tau)
    def exact_matrix(self,x,t):
        t=np.asarray(t);V,_=self._sp(x);l=self._lambda[:,None];E=np.exp(-l*t)
        if self.case in ('heat','nonsmooth','reaction'):
            C=self._coef[:,None]*E
            if self.case=='reaction':
                o=self._omega[:,None];C+=self._amp[:,None]*(l*np.sin(o*t)-o*np.cos(o*t)+o*E)/(l*l+o*o)
            Y=V@C
            if self.case=='nonsmooth':Y[:,t==0]=self.initial_x(x)[:,None]
            return Y
        if self.case=='correlated':r=np.where(np.arange(len(self._coef))%2==0,.3,-.4)[:,None];tau=t*np.exp(r*t)
        else:tau=np.sin(self._omega[:,None]*t)
        return self.lift_matrix(x,t)[0]+V@(self._coef[:,None]*tau)
    def forcing(self,z):
        # Paired evaluations without repeated pointwise matrix construction.
        t=z[:,0];x=z[:,1:];n=len(t)
        if self.case in ('heat','nonsmooth'):return np.zeros(n)
        V,L=self._sp(x)
        if self.case=='reaction':return np.sum(V*(self._amp[None,:]*np.sin(t[:,None]*self._omega)),axis=1)
        if self.case=='correlated':
            r=np.where(np.arange(len(self._coef))%2==0,.3,-.4);tau=t[:,None]*np.exp(t[:,None]*r);dt=(1+t[:,None]*r)*np.exp(t[:,None]*r)
            g=1+np.mean(x*x,axis=1);lg=self.c*g-2*np.trace(self.A)/self.d+2*x@self.b/self.d;offset=(lg-g)*np.exp(-t)
        else:
            a=t[:,None]*self._omega;tau=np.sin(a);dt=self._omega*np.cos(a);offset=0
        return offset+np.sum((V*dt+L*tau)*self._coef,axis=1)
