"""B7: variable-coefficient operator, boundary-admissible sampled resolvents.
Exact reference is reserved for diagnostics; the solver receives only f and A.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,csv,time
from pathlib import Path
import numpy as np
from scipy import linalg as la
from scipy.special import roots_legendre,betaincinv,logsumexp
from scipy.stats import qmc
from scipy.interpolate import BSpline
from scipy.fft import rfft,irfft,next_fast_len
from run_combined import strong

def mask_actions(x,v,w=None):
    """Stable product recurrence, including on faces; O(Nd), no division."""
    if w is None:w=v
    M=np.ones(len(x));lap=np.zeros(len(x));dv=lap.copy();dvv=lap.copy();dw=lap.copy()
    c=np.sqrt(15/8)
    for i in range(x.shape[1]):
        f=c*(1-x[:,i]**2); fp=-2*c*x[:,i]; fpp=-2*c
        lap=lap*f+M*fpp
        dvv=dvv*f+2*dv*fp*v[i]+M*fpp*v[i]**2
        dv=dv*f+M*fp*v[i];dw=dw*f+M*fp*w[i]
        M=M*f
    return M,lap,dv,dvv,dw

class B7:
    def __init__(self,d):
        self.d=d; self.v=np.ones(d)/np.sqrt(d)
    def coefficients(self,x):
        z=x@self.v
        return 1+.4*np.cos(np.pi*z),-.4*np.pi*np.sin(np.pi*z)
    def forcing_provider(self,x):
        M,lap,dv,dvv,_=mask_actions(x,self.v);z=x@self.v;a,ap=self.coefficients(x)
        M,lap,dv,dvv,z,a,ap=[q[:,None] for q in (M,lap,dv,dvv,z,a,ap)]
        def f(t):
            t=np.asarray(t)[None,:];s=z-.5*t;h=-np.expm1(-t);R=np.exp(-12*s*s);q=-24*s;q2=q*q-24.
            return M*R*(np.exp(-t)+12*s*h)-h*R*(a*(lap+2*q*dv+q2*M)+.3*(dvv+2*q*dv+q2*M)+ap*(dv+q*M))
        return f
    def reference(self,x,t):
        # For validation ONLY. Same benchmark as reference_profiles.py.
        M=np.prod(np.sqrt(15/8)*(1-x*x),axis=1)
        z=x@self.v
        return M[:,None]*reference_profile(z,t)

def reference_profile(z,t):
    return -np.expm1(-np.asarray(t))[None,:]*np.exp(-12*(np.asarray(z)[:,None]-.5*np.asarray(t)[None,:])**2)

def sample(d,n,seed,kind='operator'):
    """Importance sampling targeting uniform volume. Operator mixture includes
    one and two derivative-biased coordinates, based only on the known box mask.
    """
    U=qmc.Sobol(d+3,scramble=True,seed=seed).random_base2(int(np.ceil(np.log2(n))))[:n]
    K=2 if kind=='value' else 5
    choices=np.minimum((K*U[:,0]).astype(int),K-1)
    x=2*betaincinv(3,3,U[:,3:])-1
    x[choices==0]=2*U[choices==0,3:]-1
    if kind=='operator':
        i=np.minimum((d*U[:,1]).astype(int),d-1)
        j=np.minimum(((d-1)*U[:,2]).astype(int),d-2);j=j+(j>=i)
        for code in (2,3,4):
            ix=np.flatnonzero(choices==code);ii=i[ix]
            u=U[ix,3+ii]
            x[ix,ii]=2*u-1 if code==3 else np.cbrt(2*u-1)
            if code==4:
                jj=j[ix];x[ix,jj]=np.cbrt(2*U[ix,3+jj]-1)
    p0=np.maximum(15/8*(1-x*x)**2,1e-300);l0=np.log(p0);base=l0.sum(1)
    logs=[np.zeros(n),base]
    if kind=='operator':
        ratio1=3*x*x/p0;ratio2=1/p0
        # sum over i != j via stable prefix accumulation
        pair=np.zeros(n);prefix=np.zeros(n)
        for i in range(d):
            pair+=2*prefix*ratio1[:,i];prefix+=ratio1[:,i]
        logs.extend([base+np.log(np.maximum(ratio1.mean(1),1e-300)),base+np.log(ratio2.mean(1)),base+np.log(np.maximum(pair/(d*(d-1)),1e-300))])
    return x,np.exp(np.log(K)-logsumexp(logs,axis=0))

def tilted_sample(d,n,seed):
    """Operator-aware, tilted product proposals covering the coefficient direction.
    All tilts are based on the normalized box-mask variance 1/7, not the solution.
    Histograms have exact piecewise-constant densities with correct mixture weights.
    """
    from scipy.optimize import brentq
    edges=np.linspace(-1,1,4097);mid=(edges[:-1]+edges[1:])/2;dx=edges[1]-edges[0]
    p=np.stack([15/8*(1-mid*mid)**2,3*mid*mid,np.ones_like(mid)])
    # Cover a fixed number of natural standard deviations of z.
    zmax=min(5/np.sqrt(7),.75*np.sqrt(d));targets=np.linspace(-zmax,zmax,7)
    dens=[];cdf=[]
    for target in targets:
        def mean(theta):
            g=p[0]*np.exp(theta*mid);return (g@mid)/g.sum()
        theta=brentq(lambda theta:mean(theta)-target/np.sqrt(d),-100,100)
        g=p*np.exp(theta*mid)[None,:];g/=g.sum(axis=1)[:,None]*dx
        dens.append(g);cdf.append(np.column_stack([np.zeros(3),np.cumsum(g*dx,axis=1)]));cdf[-1][:,-1]=1.
    dens=np.array(dens);cdf=np.array(cdf)
    U=qmc.Sobol(d+3,scramble=True,seed=seed).random_base2(int(np.ceil(np.log2(n))))[:n]
    K=1+4*len(targets);choice=np.minimum((K*U[:,0]).astype(int),K-1)
    x=2*U[:,3:]-1;axis=np.minimum((d*U[:,1]).astype(int),d-1)
    axis2=np.minimum(((d-1)*U[:,2]).astype(int),d-2);axis2+=axis2>=axis
    for j in range(len(targets)):
        for mode in range(4):
            ids=np.flatnonzero(choice==1+4*j+mode)
            if len(ids)==0:continue
            x[ids]=np.interp(U[ids,3:].ravel(),cdf[j,0],edges).reshape(len(ids),d)
            if mode:
                i=axis[ids];x[ids,i]=np.interp(U[ids,3+i],cdf[j,2 if mode==2 else 1],edges)
                if mode==3:
                    i=axis2[ids];x[ids,i]=np.interp(U[ids,3+i],cdf[j,1],edges)
    bins=np.clip(((x+1)/dx).astype(int),0,len(mid)-1)
    logs=[np.zeros(n)]
    for j in range(len(targets)):
        f=np.maximum(dens[j,0,bins]*2,1e-300);g=dens[j,1,bins]*2/f;h=dens[j,2,bins]*2/f
        base=np.log(f).sum(1);pair=np.zeros(n);prefix=np.zeros(n)
        for i in range(d):pair+=2*prefix*g[:,i];prefix+=g[:,i]
        logs.extend([base,base+np.log(np.maximum(g.mean(1),1e-300)),base+np.log(np.maximum(h.mean(1),1e-300)),base+np.log(np.maximum(pair/(d*(d-1)),1e-300))])
    return x,np.exp(np.log(K)-logsumexp(logs,axis=0))

class RidgeDictionary:
    def __init__(self,P,spacing,degree,direction=None):
        self.P=P;self.w=P.v if direction is None else np.asarray(direction)
        # Full projected box, with knot spacing set by resolution, not reference.
        bound=np.abs(self.w).sum();n=int(np.ceil(2*bound/spacing))
        knots=np.linspace(-bound,bound,n+1)
        self.knots=np.r_[np.repeat(knots[0],degree),knots,np.repeat(knots[-1],degree)]
        self.degree=degree;self.size=len(self.knots)-degree-1
        self.spline=BSpline(self.knots,np.eye(self.size),degree,extrapolate=False)
    def eval(self,x):
        P=self.P;v,w=P.v,self.w;M,lap,dv,dvv,dw=mask_actions(x,v,w);a,ap=P.coefficients(x)
        z=np.clip(x@w,self.knots[0],self.knots[-1]);H=self.spline(z);Hp=self.spline(z,1);Hpp=self.spline(z,2)
        vw=v@w
        V=M[:,None]*H
        L=-(a*lap+.3*dvv+ap*dv)[:,None]*H-(2*a*dw+.6*vw*dv+ap*vw*M)[:,None]*Hp-(a*(w@w)+.3*vw*vw)[:,None]*M[:,None]*Hpp
        return V,L
    def profile(self,z,C):
        return BSpline.design_matrix(np.clip(z,self.knots[0],self.knots[-1]),self.knots,self.degree)@C

class SineDictionary:
    """Frozen V2 one-coordinate/disjoint-pair modes, with exact variable L."""
    def __init__(self,P,p):
        self.P=P;d=P.d
        self.modes=[()]+[((i,k),) for i in range(d) for k in range(2,p+2)]
        self.modes += [((i,k+1),(i+1,h+1)) for i in range(0,d-1,2) for k in range(1,p) for h in range(1,p-k+1)]
        self.size=len(self.modes)
    def eval(self,x):
        P=self.P;d=P.d;a,ap=P.coefficients(x);v=P.v;V=np.empty((len(x),self.size));L=np.empty_like(V)
        for j,mode in enumerate(self.modes):
            k=np.ones(d)
            for i,h in mode:k[i]=h
            theta=(np.pi/2)*(x+1)*k
            z=np.sqrt(2)*np.sin(theta);zp=np.sqrt(2)*np.cos(theta)*(np.pi/2)*k
            M=np.ones(len(x));dv=np.zeros(len(x));dvv=np.zeros(len(x))
            for i in range(d):
                dvv=dvv*z[:,i]+2*dv*zp[:,i]*v[i]-M*z[:,i]*(np.pi/2*k[i]*v[i])**2
                dv=dv*z[:,i]+M*zp[:,i]*v[i];M*=z[:,i]
            V[:,j]=M;L[:,j]=a*(np.pi/2)**2*(k@k)*M-.3*dvv-ap*dv
        return V,L

def rms(x,w,wt=None):
    if x.ndim==1:return float(np.sqrt(np.mean(w*x*x)))
    if wt is None:return np.sqrt(np.mean(w[:,None]*x*x,axis=0))
    return float(np.sqrt(np.sum(w[:,None]*x*x*wt)/len(w)))

def select_basis(V,L,w,graph,rtol,cap,normalize=True):
    sw=np.sqrt(w/len(w));X=np.vstack((V*sw[:,None],graph*L*sw[:,None])) if graph else V*sw[:,None]
    sc=la.norm(X,axis=0);ids=np.flatnonzero(sc>max(sc.max()*1e-9,1e-300))
    scale=sc[ids] if normalize else np.ones(len(ids))
    _,s,vt=la.svd(X[:,ids]/scale,full_matrices=False)
    r=min(cap,int(np.sum(s>s[0]*rtol)))
    C=np.zeros((V.shape[1],r));C[ids]=(vt[:r].T/scale[:,None])/s[:r]
    return C,s[:r]

def source_snapshots(F,w,rtol=1e-8):
    t=(1-np.cos(np.pi*np.arange(33)/32))/2;S=F(t);sw=np.sqrt(w/len(w));U,s,vt=la.svd(S*sw[:,None],full_matrices=False)
    k=int(np.sum(s>s[0]*rtol));T=vt[:k].T/s[:k]
    return S@T,T,t,s

def shifted_blocks(V,L,w,S,Sv,Vv,Lv,shifts,powers):
    """General full-variable-operator least squares backend (Cayley recurrence)."""
    sw=np.sqrt(w/len(w)) # validation weights applied separately
    blocks=[];defects=[]
    for shift in shifts:
        A=(L+shift*V)*sw[:,None];sc=np.maximum(la.norm(A,axis=0),1e-300)
        U,s,vt=la.svd(A/sc,full_matrices=False);keep=s>s[0]*1e-12
        inv=(vt[keep].T/s[keep])@U[:,keep].T/sc[:,None]
        rhs=shift*S;rhsv=shift*Sv
        for j in range(powers):
            B=inv@(sw[:,None]*rhs);blocks.append(B)
            defects.append(((L+shift*V)@B-rhs,(Lv+shift*Vv)@B-rhsv,rhs,rhsv))
            rhs=(L-shift*V)@B;rhsv=(Lv-shift*Vv)@B
    return np.column_stack(blocks),defects

def projected_distribution(d,n):
    """Independent numerical convolution of the mask-squared density.
    Midpoint probability masses; FFT convolution, no d-dimensional grid.
    """
    x=-1+(np.arange(n)+.5)*2/n
    p=(1-x*x)**2;p/=p.sum()
    m=d*(n-1)+1;M=next_fast_len(m)
    mass=irfft(rfft(p,M)**d,M)[:m]
    mass=np.maximum(mass,0);mass/=mass.sum()
    z=(-d+(d+2*np.arange(m))/n)/np.sqrt(d)
    return z,mass

def deterministic_ridge_error(D,CZ,t,wt,d,n):
    z,mass=projected_distribution(d,n);err=den=0.
    # A direct profile norm; stable, no subtractive Gram cancellation.
    for start in range(0,len(z),2048):
        zz=z[start:start+2048];m=mass[start:start+2048]
        yh=D.profile(zz,CZ);y=reference_profile(zz,t)
        err+=np.sum(m[:,None]*(yh-y)**2*wt);den+=np.sum(m[:,None]*y*y*wt)
    return np.sqrt(err/den),np.sqrt(den)

def exact_norm(d,t,wt,n=512):
    z,m=projected_distribution(d,n);den=0.
    for start in range(0,len(z),4096):
        y=reference_profile(z[start:start+4096],t);den+=np.sum(m[start:start+4096,None]*y*y*wt)
    return np.sqrt(den)

def spectrum(V,L,w):
    sw=np.sqrt(w/len(w));Q,R=la.qr(V*sw[:,None],mode='economic');H=la.solve_triangular(R.T,(Q.T@(L*sw[:,None])).T,lower=True).T
    return float(la.eigvalsh((H+H.T)/2)[0]),float(np.min(la.eigvals(H).real))

def main():
    p=argparse.ArgumentParser();p.add_argument('--dims',nargs='+',type=int,default=[2,8]);p.add_argument('--seeds',nargs='+',type=int,default=[42]);p.add_argument('--points',type=int,default=4096);p.add_argument('--validation',type=int,default=8192);p.add_argument('--spacing',type=float,default=.125);p.add_argument('--degree',type=int,default=7);p.add_argument('--sine-degree',type=int,default=7);p.add_argument('--rank',type=int,default=32);p.add_argument('--graph',type=float,default=.03);p.add_argument('--rtol',type=float,default=1e-10);p.add_argument('--source-rtol',type=float,default=1e-8);p.add_argument('--sampler',choices=['value','operator','tilted'],default='operator');p.add_argument('--raw-aux',action='store_true');p.add_argument('--methods',nargs='+',choices=['sine','sine-full','sine-rational','projected-source','ridge-full','single','repeated','many-single','wrong-direction'],default=['sine','projected-source','ridge-full','single','repeated','many-single']);p.add_argument('--pt',type=int,default=8);p.add_argument('--slabs',type=int,default=16);p.add_argument('--validation-time',type=int,default=100);p.add_argument('--deterministic',action='store_true');p.add_argument('--output',default='b7_pilot.csv');args=p.parse_args()
    if min(args.dims)<2:raise ValueError('B7 study requires d>=2')
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    z,wt=roots_legendre(args.validation_time);t=np.r_[0,(z+1)/2,1];wt=np.r_[0,wt/2,0]
    rows=[]
    for d in args.dims:
        P=B7(d);truthnorm=exact_norm(d,t,wt)
        for seed in args.seeds:
            sampler=(lambda d,n,s:tilted_sample(d,n,s)) if args.sampler=='tilted' else (lambda d,n,s:sample(d,n,s,args.sampler))
            x,w=sampler(d,args.points,seed);xv,wv=sampler(d,args.validation,seed+9999)
            F=P.forcing_provider(x);Fv=P.forcing_provider(xv);S,Scoef,ts,ss=source_snapshots(F,w,args.source_rtol);Sv=Fv(ts)@Scoef
            # Reference values are used only in diagnostic/error code below.
            Y=P.reference(xv,t);den=rms(Y,wv,wt);fnorm=rms(Fv(t),wv,wt)
            print('d',d,'seed',seed,'source rank',S.shape[1],'norm ratio',den/truthnorm,flush=True)
            pool={}
            for method in args.methods:
                st=time.perf_counter()
                kind='sine' if method.startswith('sine') else 'wrong' if method=='wrong-direction' else 'ridge'
                if kind not in pool:
                    ds=SineDictionary(P,args.sine_degree) if kind=='sine' else RidgeDictionary(P,args.spacing,args.degree,np.resize([1.,-1.],d)/np.sqrt(d) if kind=='wrong' else None)
                    V0,L0=ds.eval(x);Vv0,Lv0=ds.eval(xv);pool[kind]=(ds,V0,L0,Vv0,Lv0)
                D,V0,L0,Vv0,Lv0=pool[kind]
                # A preliminary graph-orthogonalized boundary-admissible auxiliary space.
                A,_=select_basis(V0,L0,w,args.graph,args.rtol,D.size,normalize=not args.raw_aux)
                V,L=V0@A,L0@A;Vv,Lv=Vv0@A,Lv0@A
                auxrank=V.shape[1];defect=np.nan;firstdefect=np.nan
                if method in ('sine','sine-full','ridge-full','wrong-direction'):
                    # Use entire auxiliary space; sine rank cap protects resource usage.
                    C=A if method in ('ridge-full','sine-full') else A[:,:min(args.rank,auxrank)]
                elif method=='projected-source':
                    sw=np.sqrt(w/len(w));coef=la.lstsq(V*sw[:,None],S*sw[:,None],cond=1e-11)[0]
                    T,_=select_basis(V@coef,L@coef,w,args.graph,args.rtol,args.rank);C=A@coef@T
                else:
                    mu=.6*np.pi**2*d/4
                    shifts=mu*np.array([.125,1,8])
                    if method=='many-single':shifts=mu*np.geomspace(.125,8,12)
                    powers=4 if method in ('repeated','sine-rational') else 1
                    coef,defs=shifted_blocks(V,L,w,S,Sv,Vv,Lv,shifts,powers)
                    # Compare held-out auxiliary residuals for the entire block and first actions.
                    arr=np.array([la.norm(ev*np.sqrt(wv[:,None]/len(wv)))/max(la.norm(rv*np.sqrt(wv[:,None]/len(wv))),1e-300) for _,ev,_,rv in defs])
                    defect=float(arr.max());firstdefect=float(arr[::powers].max())
                    T,_=select_basis(V@coef,L@coef,w,args.graph,args.rtol,args.rank);C=A@coef@T
                V,L=V0@C,L0@C;Vv,Lv=Vv0@C,Lv0@C;r=V.shape[1]
                # Sampled spectrum is diagnostic, never used to modify or select PDE.
                mn,mr=spectrum(V,L,w);setup=time.perf_counter()-st
                start=time.perf_counter();Z,DZ,_,_=strong(V,L,w,F,t,args.pt,args.slabs,np.zeros(r));recovery=time.perf_counter()-start
                yh=Vv@Z;err=rms(yh-Y,wv,wt)/den;res=rms(Vv@DZ+Lv@Z-Fv(t),wv,wt)/fnorm
                sw=np.sqrt(wv/len(wv));Q=la.lstsq(Vv*sw[:,None],Y*sw[:,None],cond=1e-12)[0];proj=rms(Vv@Q-Y,wv,wt)/den
                detr=detref=detdiff=np.nan
                if args.deterministic and kind=='ridge':
                    detr,detref=deterministic_ridge_error(D,C@Z,t,wt,d,512)
                    de2,dr2=deterministic_ridge_error(D,C@Z,t,wt,d,1024);detdiff=abs(de2-detr);detr=de2;detref=dr2
                row=dict(d=d,seed=seed,method=method,sampler=args.sampler,raw_aux=args.raw_aux,N=args.points,Nval=args.validation,spacing=args.spacing,degree=args.degree,pt=args.pt,slabs=args.slabs,rank_cap=args.rank,aux_rank=auxrank,rank=r,source_rank=S.shape[1],relative_rms=err,projection=proj,deterministic_rms=detr,deterministic_difference=detdiff,reference_norm=truthnorm,sampled_norm=den,deterministic_ref_norm=detref,validation_residual_relative=res,min_train_symmetric_eigenvalue=mn,min_train_real_eigenvalue=mr,max_aux_validation_defect=defect,first_aux_validation_defect=firstdefect,setup_seconds=setup,recovery_seconds=recovery)
                rows.append(row);print(row,flush=True)
                with out.open('w',newline='') as f:
                    wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
if __name__=='__main__':main()
