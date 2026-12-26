"""Scattered auxiliary resolvent collocation, no supplied modal coefficients in solver.
Data provider uses analytic heat modes for input and independent reference.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse,csv,time,json,platform
from pathlib import Path
import numpy as np
from scipy import linalg as la
from scipy.stats import qmc
from numpy.polynomial.legendre import legvander,legval,legder,leggauss
PI=np.pi

def points(d,N,seed):
    y=qmc.Sobol(d,scramble=True,seed=seed).random_base2(int(np.ceil(np.log2(N))))[:N]
    lo=np.zeros_like(y);hi=np.ones_like(y)
    for _ in range(44):
        x=(lo+hi)/2;c=x-np.sin(2*PI*x)/(2*PI);lo=np.where(c<y,x,lo);hi=np.where(c>=y,x,hi)
    return (lo+hi)/2

class Data:
    """Heat on unit cube, L=-sum a_i d_ii, sum a_i=1; analytic initial data.
    'mixed' includes additional nonlocal triple interactions. Reference never used in fit.
    """
    def __init__(self,d,case,seed):
        self.d=d;self.a=np.linspace(.5,1.5,d);self.a/=self.a.sum()
        rng=np.random.default_rng(seed);modes=[()];coeff=[1.]
        for i in range(d):
            for n in (1,3,5,7):
                modes.append(((i,n),));coeff.append(rng.normal()/(np.sqrt(d)*(1+n)**.65))
        for i in range(d):
            j=(i+1)%d
            if d!=2 or i==0:
                modes.append(((i,1),(j,2)));coeff.append(.4*rng.normal()/np.sqrt(d))
        if case=='mixed':
            for i in range(d):
                idx=rng.choice(d,3,replace=False);modes.append(tuple((int(j),int(n)) for j,n in zip(idx,[2,3,1])));coeff.append(.65*rng.normal()/np.sqrt(d))
        self.modes=modes;self.coeff=np.array(coeff);self.lam=PI**2*np.array([1+sum(self.a[i]*((n+1)**2-1) for i,n in m) for m in modes])
    def matrix(self,x):
        s=np.cos(PI*x);U=[np.ones_like(s),2*s]
        for n in range(2,8):U.append(2*s*U[-1]-U[-2])
        return np.column_stack([np.prod([U[n][:,i] for i,n in m],axis=0) if m else np.ones(len(x)) for m in self.modes])
    def given(self,x):
        B=self.matrix(x);return B@self.coeff,B@(self.lam*self.coeff),B@(self.lam**2*self.coeff)
    def given_first(self,x):
        B=self.matrix(x);return B@self.coeff,B@(self.lam*self.coeff)
    def reference(self,x,t):return self.matrix(x)@(self.coeff[:,None]*np.exp(-self.lam[:,None]*t))
    def exact_aux(self,x,s):return self.matrix(x)@(-self.lam*self.coeff/(self.lam+s))

def pool(x,a,p):
    # fixed Legendre products in cos(pi*x), multiplied by normalized sine-product mask
    N,d=x.shape;s=np.cos(PI*x);P=legvander(s,p);op=np.empty_like(P)
    for n in range(p+1):
        c=np.eye(p+1)[n];op[:,:,n]=3*s*legval(s,legder(c))-(1-s*s)*legval(s,legder(c,2))
    v=[np.ones(N)];l=[PI**2*np.ones(N)]
    for i in range(d):
        for k in range(1,p+1):
            q=P[:,i,k];v.append(q);l.append(PI**2*(q+a[i]*op[:,i,k]))
    for i in range(d):
        j=(i+1)%d
        if d==2 and i==1:continue
        for k in range(1,p):
            for m in range(1,p-k+1):
                q=P[:,i,k]*P[:,j,m];v.append(q);l.append(PI**2*(q+a[i]*op[:,i,k]*P[:,j,m]+a[j]*P[:,i,k]*op[:,j,m]))
    return np.column_stack(v),np.column_stack(l)

def assemble(data,x,p):
    v,l=pool(x,data.a,p);g,lg,l2g=data.given(x)
    return np.column_stack([v,g,-lg]),np.column_stack([l,lg,-l2g]),g,-lg

def orth(V,L):
    sc=np.maximum(la.norm(V,axis=0),1e-30);U,s,W=la.svd(V/sc,full_matrices=False);keep=s>s[0]*1e-10
    C=(W[keep].T/sc[:,None])/s[keep];return V@C,L@C,C

def aux_bank(V,L,F,shifts):
    cols=[]
    for s in shifts:
        A=L+s*V;sc=np.maximum(la.norm(A,axis=0),1e-30);cols.append(la.lstsq(A/sc,F,cond=1e-12,lapack_driver='gelsy')[0]/sc)
    return np.column_stack(cols)

def compress(V,B,r):
    W=V@B;sc=np.maximum(la.norm(W,axis=0),1e-30);_,s,C=la.svd(W/sc,full_matrices=False);k=min(r,np.sum(s>s[0]*1e-10));return (B/sc)@C[:k].T/s[:k]

def temporal(t,p,scale):
    den=np.log1p(scale);z=2*np.log1p(scale*t)/den-1
    v=legvander(z,p)[:,1:]-(-1.)**np.arange(1,p+1)
    dv=np.column_stack([legval(z,legder(np.eye(p+1)[k])) for k in range(1,p+1)])*(2*scale/(den*(1+scale*t)))[:,None]
    return v,dv

def strong(V,L,F,t,p,scale=1024):
    z,w=leggauss(max(64,3*p));tt=np.expm1((z+1)*np.log1p(scale)/2)/scale;w=w*np.log1p(scale)*(1+scale*tt)/(2*scale)
    T,D=temporal(tt,p,scale);_,R=la.qr(np.column_stack([V,L,F]),mode='economic');r=V.shape[1];A,B,c=R[:,:r],R[:,r:2*r],R[:,-1]
    mat=np.kron(np.sqrt(w[:,None])*D,A)+np.kron(np.sqrt(w[:,None])*T,B);rhs=(np.sqrt(w[:,None])*c).ravel();sc=np.maximum(la.norm(mat,axis=0),1e-30)
    co=la.lstsq(mat/sc,rhs,cond=1e-12,lapack_driver='gelsy')[0]/sc;co=co.reshape(p,r).T;tv,td=temporal(t,p,scale);return co@tv.T,co@td.T

def galerkin(V,L,F,t):
    H=la.lstsq(V,L,cond=1e-12)[0];b=la.lstsq(V,F,cond=1e-12)[0];ev,U=la.eig(H);coef=la.solve(U,b.astype(complex));et=np.exp(-ev[:,None]*t);z=U@(coef[:,None]*(-np.expm1(-ev[:,None]*t))/ev[:,None]);dz=U@(coef[:,None]*et)
    if np.max(np.abs(z.imag))>1e-7*max(1,np.max(np.abs(z.real))):raise RuntimeError('complex reconstruction')
    return z.real,dz.real

def errors(V,L,g,F,C,Z,DZ,Y,w):
    yh=g[:,None]+(V@C)@Z;err=yh-Y;r=(V@C)@DZ+(L@C)@Z-F[:,None]
    rms=lambda q:np.sqrt(np.mean(np.sum(q*q*w,axis=1)))
    return dict(relative_rms=rms(err)/rms(Y),correction_relative=rms(err)/rms(Y-g[:,None]),residual_relative=rms(r)/(la.norm(F)/np.sqrt(len(F))),final_relative=la.norm(err[:,-1])/max(la.norm(Y[:,-1]),1e-30))

def append(path,row):
    with open(path,'a',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(row));
        if f.tell()==0:wr.writeheader()
        wr.writerow(row)

def run(d,case,seed,N,Nv,degrees,ranks,out,auxout,p_time):
    data=Data(d,case,seed);x=points(d,N,seed);xv=points(d,Nv,seed+9107);t=np.unique(np.r_[0,np.geomspace(1e-6,1,120),np.linspace(0,1,201)]);w=np.r_[(t[1]-t[0])/2,(t[2:]-t[:-2])/2,(t[-1]-t[-2])/2];Y=data.reference(xv,t);shifts=np.geomspace(1,1024,12)
    for p in degrees:
        start=time.perf_counter();V,L,g,F=assemble(data,x,p);assembly=time.perf_counter()-start;Vv,Lv,gv,Fv=assemble(data,xv,p)
        start=time.perf_counter();Vw,Lw,C0=orth(V,L);ortht=time.perf_counter()-start;M=Vw.shape[1]
        base=dict(d=d,case=case,seed=seed,degree=p,N=N,Nval=Nv,pool_columns=V.shape[1],pool_rank=M,assembly_seconds=assembly)
        def record(name,C,setup,solves,method):
            rank=C.shape[1];start=time.perf_counter();Z,DZ=(strong(V@C,L@C,F,t,p_time) if method=='strong' else galerkin(V@C,L@C,F,t));fit=time.perf_counter()-start
            row=dict(base,method=name,rank=rank,temporal_degree=p_time if method=='strong' else 0,coefficients=rank*p_time if method=='strong' else rank,auxiliary_solves=solves,setup_seconds=setup,recovery_seconds=fit,total_seconds=assembly+setup+fit,**errors(Vv,Lv,gv,Fv,C,Z,DZ,Y,w));append(out,row);print(d,case,p,name,rank,'err',f"{row['relative_rms']:.4g}",'sec',f"{row['total_seconds']:.2f}",flush=True)
        record('full_pool_projected_galerkin',C0,ortht,0,'galerkin')
        for name,k in [('source_only',1),('initial_and_source',2)]:
            B=np.eye(V.shape[1])[:,-k:];record(name+'_galerkin',compress(V,B,k),0,0,'galerkin')
        if M<=40:record('full_pool_strong',C0,ortht,0,'strong')
        start=time.perf_counter();B=C0@aux_bank(Vw,Lw,F,shifts);at=time.perf_counter()-start
        for j,s in enumerate(shifts):
            v=Vv@B[:,j];r=(Lv+s*Vv)@B[:,j]-Fv;ref=data.exact_aux(xv,s);append(auxout,dict(base,shift=s,relative_aux_residual=la.norm(r)/la.norm(Fv),relative_aux_solution_error=la.norm(v-ref)/la.norm(ref),aux_error_rms=la.norm(v-ref)/np.sqrt(Nv),estimated_bound_rms=la.norm(r)/np.sqrt(Nv)/(PI**2+s)))
        for rank in ranks:
            start=time.perf_counter();C=compress(V,B,rank);setup=ortht+at+time.perf_counter()-start
            for method in ('galerkin','strong'):record('resolvent_'+method,C,setup,len(shifts),method)

def main():
    a=argparse.ArgumentParser();a.add_argument('--dims',nargs='+',type=int,default=[4,8,16,32]);a.add_argument('--cases',nargs='+',default=['structured','mixed']);a.add_argument('--seeds',nargs='+',type=int,default=[42]);a.add_argument('--degrees',nargs='+',type=int,default=[2,4]);a.add_argument('--ranks',nargs='+',type=int,default=[2,4,8]);a.add_argument('--N',type=int,default=1024);a.add_argument('--Nval',type=int,default=2048);a.add_argument('--time-degree',type=int,default=12);a.add_argument('--output',default='pilot.csv');args=a.parse_args();out=Path(args.output);aux=out.with_name(out.stem+'_aux.csv')
    if out.exists() or aux.exists():raise FileExistsError(out)
    out.with_suffix('.json').write_text(json.dumps(dict(args=vars(args),python=platform.python_version(),numpy=np.__version__,threads=1,shifts=list(np.geomspace(1,1024,12)),note='mask-squared importance sampling; analytic data provider supplies G, LG, L2G; reference only for validation'),indent=2))
    for d in args.dims:
        for case in args.cases:
            for seed in args.seeds:run(d,case,seed,args.N,args.Nval,args.degrees,args.ranks,out,aux,args.time_degree)
if __name__=='__main__':main()
