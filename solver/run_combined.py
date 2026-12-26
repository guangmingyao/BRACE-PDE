"""Common benchmark runner. Frozen methods, explicit applicability, no exact data in fitting."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,csv,json,time,platform,traceback
from pathlib import Path
import numpy as np
from scipy import linalg as la
from scipy.special import roots_legendre
from scipy.integrate import solve_ivp
from numpy.polynomial.legendre import legvander,legval,legder
from benchmarks import PDE,CASES,sample,spatial_modes
from legacy_core import Dictionary,scaled_lstsq,cloud,traces

from combined_space import source_space,operator_space,join_spaces

NEW_METHODS=['si-matched','combined-union','combined-matched','combined-galerkin','combined-matched-galerkin']
METHODS=['lift-only','ba-single','ba-multi','direct-penalty','source-snapshot','source-projected','operator-strong','operator-galerkin','full-strong','full-galerkin','sine-galerkin-direct','fd-cn','cheb-cn']+NEW_METHODS

def pool(P,x,p,kind):
    if kind=='sine':
        modes=[()]+[((i,k),) for i in range(P.d) for k in range(2,p+2)]
        modes += [((i,k+1),(i+1,h+1)) for i in range(0,P.d-1,2) for k in range(1,p) for h in range(1,p-k+1)]
        return spatial_modes(x,modes,P.A,P.b,P.c)
    banks=[P.p_trial] if kind=='single' else [P.p_trial,2*P.p_trial]
    out=[]
    for m in banks:
        D=Dictionary(P,'pair',0,p,mask_power=m);z=np.column_stack([np.ones(len(x)),x]);v,Dv=D.design(z,'masked');out.append((v,Dv-v))
    return tuple(np.hstack([v[j] for v in out]) for j in (0,1))

def orth(V,L,w):
    X=V*np.sqrt(w[:,None]);sc=np.maximum(la.norm(X,axis=0),1e-30);_,s,vt=la.svd(X/sc,full_matrices=False);keep=s>s[0]*1e-10
    C=(vt[keep].T/sc[:,None])/s[keep]*np.sqrt(len(w));return V@C,L@C,C

def compress(V,B,w,r):
    X=V@B*np.sqrt(w[:,None]);sc=np.maximum(la.norm(X,axis=0),1e-30);_,s,vt=la.svd(X/sc,full_matrices=False);keep=min(r,np.sum(s>s[0]*1e-10));return (B/sc)@vt[:keep].T/s[:keep,None].T*np.sqrt(len(w))

def time_basis(t,p):
    z=2*t-1;v=legvander(z,p)[:,1:]-(-1.)**np.arange(1,p+1);dv=np.column_stack([2*legval(z,legder(np.eye(p+1)[k])) for k in range(1,p+1)]);return v,dv

def strong(V,L,w,Ffun,t,p,slabs,initial):
    # continuous local time-polynomial residual minimization; same formulation as v2 slabs.
    r=V.shape[1]; sw=np.sqrt(w/len(w));Q,R=la.qr(np.column_stack([V,L])*sw[:,None],mode='economic');A,B=R[:,:r],R[:,r:];nq=max(12,2*p+2);z,wt=roots_legendre(nq);q=(z+1)/2;wt=wt/2;T,D=time_basis(q,p);TV,DV=time_basis(np.array([1.]),p);out=np.empty((r,len(t)));der=np.empty_like(out);a=initial.copy();dt=1/slabs
    mat=np.kron(np.sqrt(wt[:,None])*D/dt,A)+np.kron(np.sqrt(wt[:,None])*T,B);sc=np.maximum(la.norm(mat,axis=0),1e-30);U,s,W=la.svd(mat/sc,full_matrices=False);keep=s>s[0]*1e-12;inv=(W[keep].T/s[keep])@U[:,keep].T/sc[:,None]
    for j in range(slabs):
        fq=Q.T@(sw[:,None]*Ffun((j+q)*dt));rhs=(np.sqrt(wt[:,None])*(fq-B@a[:,None]).T).ravel();c=(inv@rhs).reshape(p,r).T
        ix=(t>=j*dt-1e-14)&((t<(j+1)*dt-1e-14) if j<slabs-1 else (t<=1+1e-14));tv,td=time_basis(np.clip(t[ix]/dt-j,0,1),p);out[:,ix]=a[:,None]+c@tv.T;der[:,ix]=c@td.T/dt;a=a+(c@TV.T)[:,0]
    return out,der,int(sum(keep)),r*p*slabs

def galerkin(V,L,w,Ffun,t,initial,nstep):
    sw=np.sqrt(w/len(w));P=la.pinv(V*sw[:,None]);H=P@(L*sw[:,None]);grid=np.linspace(0,1,nstep+1);f=P@(Ffun(grid)*sw[:,None]);dt=1/nstep;I=np.eye(len(initial));lu=la.lu_factor(I+dt/2*H);B=I-dt/2*H;C=[initial.copy()]
    for k in range(nstep):C.append(la.lu_solve(lu,B@C[-1]+dt/2*(f[:,k]+f[:,k+1])))
    C=np.array(C).T;Z=np.array([np.interp(t,grid,c) for c in C]);DZ=(P@(Ffun(t)*sw[:,None]))-H@Z;return Z,DZ,len(initial),len(initial)

def source_direct(P,x,w,xv,seed,times,fd_step=2e-5):
    if not np.isfinite(fd_step) or fd_step<=0:raise ValueError("fd_step must be finite and positive")
    # Original v1 snapshot principle: compress values, remove sampled trace,
    # then finite-difference L actions. No source projection or exact modes.
    count=[0]
    def F(y):count[0]+=len(y)*len(times);return P.forcing_matrix(y,times)-P.lift_matrix(y,times)[1]
    S=F(x);sw=np.sqrt(w/len(w));sc=np.maximum(la.norm(S*sw[:,None],axis=0),1e-30);_,s,vt=la.svd(S*sw[:,None]/sc,full_matrices=False)
    if s[0]<1e-13:raise ValueError('zero source snapshot span')
    keep=s>s[0]*1e-10;C=(vt[keep].T/sc[:,None])/s[keep]
    b,_=traces(P.d,'sobol',seed+715,16,0);T=F(b[:,1:])@C;_,s,v=la.svd(T,full_matrices=True);rk=int(np.sum(s>max(1e-8,s[0]*1e-9))) if len(s) else 0;C=C@v[rk:].T
    if C.shape[1]==0:raise ValueError('empty sampled trace nullspace')
    def val(y):return F(y)@C
    def op(y):
        V=val(y);L=P.c*V;h0=fd_step
        # one-sided or central differences along eigendirections and drift axes
        def diff(v,second):
            active=np.abs(v)>1e-14;u=v[active];z=y[:,active];pos=np.min(np.where(u>0,(1-z)/abs(u),(1+z)/abs(u)),axis=1);neg=np.min(np.where(u>0,(1+z)/abs(u),(1-z)/abs(u)),axis=1);out=np.empty_like(V);m=np.minimum(pos,neg)>h0*1.01
            if m.any():out[m]=(val(y[m]+h0*v)-2*V[m]+val(y[m]-h0*v))/h0**2 if second else (val(y[m]+h0*v)-val(y[m]-h0*v))/(2*h0)
            for sign in [-1,1]:
                k=~m&((pos>=neg) if sign==1 else (neg>pos));
                if k.any():
                    h=np.minimum(h0,.3*(pos if sign==1 else neg)[k]);step=sign*h[:,None]*v;v1=val(y[k]+step);v2=val(y[k]+2*step)
                    out[k]=(2*V[k]-5*v1+4*v2-val(y[k]+3*step))/h[:,None]**2 if second else sign*(-3*V[k]+4*v1-v2)/(2*h[:,None])
            return out
        ev,U=la.eigh(P.A)
        for a,v in zip(ev,U.T):L-=a*diff(v,True)
        for a,v in zip(P.b,np.eye(P.d)):
            if a:L+=a*diff(v,False)
        return V,L
    V,L=op(x);q=val(xv);bt,_=traces(P.d,'sobol',seed+812,16,0);trace=float(np.max(np.abs(val(bt[:,1:]))));return V,L,q,val(bt[:,1:]),count[0]

def grid(P,k,nt,t,xv,method,cap):
    from scipy import sparse as sp
    from scipy.sparse.linalg import splu
    from scipy.interpolate import RegularGridInterpolator
    d=P.d;n=k+1
    if n**d>cap:raise ResourceWarning('tensor grid cap')
    x=np.linspace(-1,1,n) if method=='fd-cn' else -np.cos(np.pi*np.arange(n)/k)
    if method=='fd-cn':
        h=2/k;D=sp.diags([-np.ones(n-1),np.ones(n-1)],[-1,1])/(2*h);H=sp.diags([np.ones(n-1),-2*np.ones(n),np.ones(n-1)],[-1,0,1])/h**2
    else:
        b=(-1.)**np.arange(n);b[[0,-1]]*=.5;dx=x[:,None]-x[None,:];D=np.divide(b[None,:]/b[:,None],dx,out=np.zeros_like(dx),where=dx!=0);D-=np.diag(D.sum(1));H=D@D;D=sp.csr_matrix(D);H=sp.csr_matrix(H)
    X=np.stack(np.meshgrid(*([x]*d),indexing='ij'),-1).reshape(-1,d);ii=np.flatnonzero(np.all(abs(X)<1-1e-12,axis=1));bb=np.flatnonzero(np.any(abs(X)>=1-1e-12,axis=1));Id=sp.eye(n,format='csr')
    def tensor(ops):
        a=sp.csr_matrix([[1.]])
        for j in range(d):a=sp.kron(a,ops.get(j,Id),format='csr')
        return a
    L=P.c*sp.eye(len(X),format='csr')
    for i in range(d):
        L=L-P.A[i,i]*tensor({i:H})+P.b[i]*tensor({i:D})
        for j in range(i):
            if P.A[i,j]:L=L-2*P.A[i,j]*tensor({i:D,j:D})
    L=L.tocsr();A=L[ii][:,ii];B=L[ii][:,bb];dt=1/nt;I=sp.eye(len(ii));lu=splu((I+dt/2*A).tocsc());R=I-dt/2*A;tg=np.linspace(0,1,nt+1);F=P.forcing_matrix(X[ii],tg);G=P.lift_matrix(X[bb],tg)[0] if P.case=='correlated' else np.zeros((len(bb),nt+1));F-=B@G;u=P.initial_x(X);hist=[u.copy()]
    for j in range(nt):u[ii]=lu.solve(R@u[ii]+dt/2*(F[:,j]+F[:,j+1]));u[bb]=G[:,j+1];hist.append(u.copy())
    hist=np.array(hist).reshape((nt+1,)+(n,)*d)
    if method=='fd-cn':
        interp=RegularGridInterpolator((tg,)+ (x,)*d,hist);Z=np.column_stack([np.tile(t,len(xv)),np.repeat(xv,len(t),axis=0)]);Y=interp(Z).reshape(len(xv),len(t))
    else:
        # tensor barycentric spatial interpolation, then linear temporal interpolation
        Y=np.empty((len(xv),len(t)));flat=hist.reshape(nt+1,-1)
        for start in range(0,len(xv),64):
            q=xv[start:start+64];weights=[]
            for i in range(d):
                dx=q[:,i,None]-x;hit=abs(dx)<1e-14;v=np.divide(b,dx,out=np.zeros_like(dx),where=~hit);v[hit.any(1)]=hit[hit.any(1)];weights.append(v/v.sum(1)[:,None])
            a=weights[0]
            for w in weights[1:]:a=(a[:,:,None]*w[:,None,:]).reshape(len(q),-1)
            vals=a@flat.T;Y[start:start+len(q)]=np.array([np.interp(t,tg,v) for v in vals])
    return Y,len(ii),len(X),len(ii)*(nt+1)

def run(P,args,seed,emit):
    # Count external data-provider requests (scalar point/time locations, not FLOPs).
    # The shared preamble is charged separately; legacy data_queries is retained.
    counts={k:0 for k in ('forcing','lift','initial','boundary','trace')};depth=[0]
    def wrap(fn,key,paired):
        def counted(*a,**kw):
            if depth[0]==0:counts[key]+=len(a[0]) if paired else len(a[0])*len(a[1])
            depth[0]+=1
            try:return fn(*a,**kw)
            finally:depth[0]-=1
        return counted
    for attr,key,paired in [('forcing_matrix','forcing',False),('forcing','forcing',True),('lift_matrix','lift',False),('initial_x','initial',True),('initial','initial',True),('boundary','boundary',True),('trace','trace',True)]:
        setattr(P,attr,wrap(getattr(P,attr),key,paired))
    shared_start=time.perf_counter()
    d=P.d;case=P.case;x,w=sample(d,args.N,seed,args.sampler);xv,wv=sample(d,args.validation,seed+9999,'mixture');tv,tw=roots_legendre(args.validation_time);t=np.r_[0,(tv+1)/2,1];wt=np.r_[0,tw/2,0];G,Gop=P.lift_matrix(x,t);Gv,_=P.lift_matrix(xv,t);Ffun=lambda tt:P.forcing_matrix(x,tt)-P.lift_matrix(x,tt)[1];Y=P.exact_matrix(xv,t);u0=P.initial_x(x);uv=P.initial_x(xv);rms=lambda z:np.sqrt(np.sum(wv[:,None]*z*z*wt)/len(xv));den=rms(Y);cor=rms(Y-Gv);sv=la.svdvals(np.sqrt(wv[:,None]*wt)*Y);effective_rank=int(np.sum(sv>sv[0]*1e-2));base=dict(temporal_rank_1e2=effective_rank,case=case,d=d,seed=seed,p=args.degree,pt=args.time_degree,slabs=args.slabs,N=len(x),Nval=len(xv),sampler=args.sampler)
    shared_seconds=time.perf_counter()-shared_start;shared_counts=counts.copy()
    def record(name,Yh,start,rank=0,coeff=0,queries=0,trace=0,aux=0,nodes=0,detail='',setup=0,steps=0,**extra):
        emit(dict(base,method=name,status='ok',spatial_rank=rank,coefficients=coeff,aux_solves=aux,grid_nodes=nodes,steps=steps,data_queries=queries,setup_seconds=setup,total_seconds=time.perf_counter()-start,relative_rms=rms(Yh-Y)/den,correction_relative=rms(Yh-Y)/cor if cor>1e-15 else '',initial_rms=np.sqrt(np.mean(wv*(Yh[:,0]-uv)**2)),boundary_sample_max=trace,detail=detail,shared_seconds=shared_seconds,shared_data_requests=sum(shared_counts.values()),provider_requests=sum(counts.values()),**{k+'_requests':v for k,v in counts.items()},**extra))
    def skip(name,status,detail):emit(dict(base,method=name,status=status,detail=detail))
    for name in args.methods:
        P._cache=[]
        for key in counts:counts[key]=0
        start=time.perf_counter()
        try:
            if name=='lift-only':record(name,Gv,start,detail='lift only; zero lift in nonsmooth and nonseparable cases');continue
            if name in ('fd-cn','cheb-cn'):
                if d>3:raise ResourceWarning(f'not run above 3D; full tensor nodes={(args.grid+1)**d}')
                Yh,r,n,q=grid(P,args.grid,args.steps,t,xv,name,args.grid_cap);record(name,Yh,start,r,r,q,0,0,n,'grid interpolation included',steps=args.steps);continue
            if name=='direct-penalty':
                # Same prescribed data, mixed spatial sampling; old penalty scale repaired
                # for homogeneous f. All tuning uses independent PDE and trace samples.
                D=Dictionary(P,'pair',args.time_degree,args.degree)
                if D.M>args.max_coeff:raise ResourceWarning('direct coefficient cap')
                def paired(x,w,seed):
                    ts=np.random.default_rng(seed).uniform(0,1,(len(x),4));return np.column_stack([ts.ravel(),np.repeat(x,4,axis=0)]),np.repeat(w,4)
                Z,wz=paired(x,w,seed+54);xt,wtune=sample(d,args.N,seed+74,'mixture');T,ww=paired(xt,wtune,seed+75)
                B,I=traces(d,'sobol',seed+64,16,128);TB,TI=traces(d,'sobol',seed+84,8,128)
                _,L=D.design(Z,'raw');f=P.forcing(Z);_,Lt=D.design(T,'raw');ft=P.forcing(T)
                Cb,_=D.design(B,'raw',False);Ci,_=D.design(I,'raw',False);gb=P.trace(B);gi=P.trace(I)
                Cbt,_=D.design(TB,'raw',False);Cit,_=D.design(TI,'raw',False);gbt=P.trace(TB);git=P.trace(TI)
                us=max(np.sqrt(np.mean(w*u0*u0)),np.sqrt(np.mean(gb*gb)),np.sqrt(np.mean(wz*f*f)),1e-10);fs=max(np.sqrt(np.mean(wz*f*f)),us,1e-10)
                L=L*np.sqrt(wz[:,None]/len(Z))/fs;f=f*np.sqrt(wz/len(Z))/fs
                Cb=Cb/(np.sqrt(len(B))*us);gb=gb/(np.sqrt(len(B))*us);Ci=Ci/(np.sqrt(len(I))*us);gi=gi/(np.sqrt(len(I))*us)
                best=None
                for lam in (.1,1,10,100,1000):
                    a,rr,cond=scaled_lstsq(np.vstack([L,np.sqrt(lam)*Cb,np.sqrt(lam)*Ci]),np.r_[f,np.sqrt(lam)*gb,np.sqrt(lam)*gi]);score=np.mean(ww*(Lt@a-ft)**2)/fs**2+(np.mean((Cbt@a-gbt)**2)+np.mean((Cit@a-git)**2))/us**2
                    if best is None or score<best[0]:best=(score,a,lam)
                _,a,lam=best;Zval=np.column_stack([np.tile(t,len(xv)),np.repeat(xv,len(t),axis=0)]);pred=np.concatenate([D.design(Zval[j:j+256],'raw',False)[0]@a for j in range(0,len(Zval),256)]).reshape(len(xv),len(t));BV,_=traces(d,'sobol',seed+990,8,0);trace=float(np.max(np.abs(D.design(BV,'raw',False)[0]@a-P.trace(BV))));record(name,pred,start,0,D.M,len(Z)+len(B)+len(I)+len(T)+len(TB)+len(TI),trace,detail=f'global temporal degree; penalty={lam}; independent data tuning');continue
            if name in NEW_METHODS:
                # Direct source functions and legacy OA; no exact solution queries.
                ss=time.perf_counter();S,qs,sinfo=source_space(P,x,w,xv,seed,fd_step=getattr(args,"fd_step",2e-5));source_seconds=time.perf_counter()-ss
                if name=='si-matched' and S is None:raise ValueError(sinfo)
                O=None;qo=na=0;operator_seconds=0.;oinfo=''
                if name!='si-matched':
                    os_=time.perf_counter();O,qo,na=operator_space(P,x,w,xv,seed,args.degree,args.rank,Ffun,u0);operator_seconds=time.perf_counter()-os_
                cap=args.rank if 'matched' in name else None
                H,ns,no,small=join_spaces(S,O,w,cap)
                V,L,Vv,Vb=H.arrays();r=H.rank
                if r>len(x)//2:raise ResourceWarning(f'insufficient combined spatial sampling: rank={r}, N={len(x)}; require N>=2*rank')
                if r*args.time_degree>args.max_coeff and not name.endswith('galerkin'):raise ResourceWarning('local strong coefficient cap')
                init=la.lstsq(V*np.sqrt(w[:,None]),(u0-G[:,0])*np.sqrt(w),cond=1e-11)[0] if P.case=='nonsmooth' else np.zeros(r)
                setup=time.perf_counter()-start;recovery_start=time.perf_counter()
                if name.endswith('galerkin'):
                    Z,DZ,_,coef=galerkin(V,L,w,Ffun,t,init,args.steps);qfit=len(x)*(args.steps+1+len(t));steps=args.steps
                else:
                    Z,DZ,_,coef=strong(V,L,w,Ffun,t,args.time_degree,args.slabs,init);qfit=len(x)*args.slabs*max(12,2*args.time_degree+2);steps=0
                recovery_seconds=time.perf_counter()-recovery_start
                # Diagnostic at common evaluation times, on TRAINING spatial points.
                # Not an independent residual or a certificate. Charged in request count.
                fcheck=Ffun(t);rcheck=fcheck-V@DZ-L@Z
                norm=lambda a:np.sqrt(np.sum(w[:,None]*wt*a*a)/len(x))
                diag=norm(rcheck);rel=diag/max(norm(fcheck),1e-30)
                trace=float(np.max(np.abs(Vb@Z)))
                record(name,Gv+Vv@Z,start,r,coef,qs+qo+qfit+fcheck.size,trace,na,detail=f'{sinfo}; SI priority; union rtol=1e-8; '+('initial projection' if P.case=='nonsmooth' else 'zero correction initial trace'),setup=setup,steps=steps,source_rank=S.rank if S is not None else 0,operator_rank=O.rank if O is not None else 0,retained_si=ns,retained_oa=no,min_oa_relative_singular=small,source_seconds=source_seconds,operator_seconds=operator_seconds,recovery_seconds=recovery_seconds,training_residual_rms=diag,training_residual_relative=rel,trace_certification='sampled only' if ns else 'analytic sine trace (up to roundoff)')
                continue
            if name=='source-snapshot':
                if P.case=='nonsmooth':raise ValueError('zero lifted forcing; source-only construction not applicable')
                V,L,Vv,Vb,queries=source_direct(P,x,w,xv,seed,(1-np.cos(np.pi*np.arange(33)/32))/2,fd_step=getattr(args,"fd_step",2e-5));V,L,C=orth(V,L,w);Vv=Vv@C;Vb=Vb@C;trace=0.
                if P.case=='nonsmooth':raise ValueError('zero lifted forcing; initial data not represented by source-only method')
                naux=0
            else:
                kind='single' if name=='ba-single' else 'multi' if name=='ba-multi' else 'sine';V0,L0=pool(P,x,args.degree,kind);Vv0,_=pool(P,xv,args.degree,kind);V,L,C=orth(V0,L0,w);Vv=Vv0@C;trace=0.;queries=0;naux=0
                if V.shape[1]>len(x)//2:raise ResourceWarning(f'insufficient auxiliary spatial sampling: rank={V.shape[1]}, N={len(x)}; require N>=2*rank')
                if name in ('source-projected','operator-strong','operator-galerkin'):
                    S=Ffun((1-np.cos(np.pi*np.arange(33)/32))/2);queries+=S.size;sw=np.sqrt(w/len(w));B=la.lstsq(V*sw[:,None],S*sw[:,None],cond=1e-11)[0]
                    if P.case=='nonsmooth' and name.startswith('operator'):
                        # initial data direction is needed when f=0 and a static lift is not in D(L)
                        B=la.lstsq(V*sw[:,None],u0*sw,cond=1e-11)[0][:,None];S=V@B
                    if la.norm(B)<1e-13:raise ValueError('zero source snapshot span')
                    if name.startswith('operator'):
                        _,s,U=la.svd(S*sw[:,None],full_matrices=False);keep=s>s[0]*1e-9;S=S@U[keep].T;blocks=[B]
                        for shift in np.geomspace(1,256,8):blocks.append(la.lstsq((L+shift*V)*sw[:,None],S*sw[:,None],cond=1e-11)[0]);naux+=S.shape[1]
                        B=np.column_stack(blocks)
                    C=compress(V,B,w,args.rank);V,L,Vv=V@C,L@C,Vv@C
            r=V.shape[1]
            if r>len(x)//2:raise ResourceWarning(f'insufficient spatial sampling: rank={r}, N={len(x)}; require N>=2*rank')
            if not r:raise ValueError('empty space')
            direct_sine=name=='sine-galerkin-direct' and P.case!='correlated'
            localGv=np.zeros_like(Gv) if direct_sine else Gv
            localF=(lambda tt:P.forcing_matrix(x,tt)) if direct_sine else Ffun
            init=la.lstsq(V*np.sqrt(w[:,None]),(u0 if direct_sine else u0-G[:,0])*np.sqrt(w),cond=1e-11)[0] if P.case=='nonsmooth' or direct_sine else np.zeros(r)
            if r*args.time_degree>args.max_coeff and not (name.endswith('galerkin') or name=='sine-galerkin-direct'):raise ResourceWarning('local strong coefficient cap')
            setup=time.perf_counter()-start
            if name.endswith('galerkin') or name=='sine-galerkin-direct':Z,DZ,_,coef=galerkin(V,L,w,localF,t,init,args.steps);queries+=len(x)*(args.steps+1+len(t));steps=args.steps
            else:Z,DZ,_,coef=strong(V,L,w,localF,t,args.time_degree,args.slabs,init);queries+=len(x)*args.slabs*max(12,2*args.time_degree+2);steps=0
            if name=='source-snapshot':trace=float(np.max(np.abs(Vb@Z)))
            record(name,localGv+Vv@Z,start,r,coef,queries,trace,naux,detail='sampled trace nullspace (not certified)' if name=='source-snapshot' else 'exact lateral trace; initial projection' if direct_sine or P.case=='nonsmooth' else 'exact initial and lateral traces',setup=setup,steps=steps)
        except ResourceWarning as e:skip(name,'resource_skip',str(e))
        except ValueError as e:skip(name,'not_applicable_or_failed',str(e))
        except Exception as e:skip(name,'failed',repr(e));traceback.print_exc()

def main():
    a=argparse.ArgumentParser();a.add_argument('--dims',nargs='+',type=int,default=[1,2,3,8,16]);a.add_argument('--cases',nargs='+',choices=CASES,default=list(CASES));a.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS);a.add_argument('--seeds',nargs='+',type=int,default=[42]);a.add_argument('--degree',type=int,default=4);a.add_argument('--time-degree',type=int,default=5);a.add_argument('--slabs',type=int,default=8);a.add_argument('--N',type=int,default=256);a.add_argument('--validation',type=int,default=512);a.add_argument('--validation-time',type=int,default=80);a.add_argument('--rank',type=int,default=8);a.add_argument('--steps',type=int,default=128);a.add_argument('--grid',type=int,default=10);a.add_argument('--grid-cap',type=int,default=15000);a.add_argument('--max-coeff',type=int,default=1200);a.add_argument('--sampler',choices=['mixture','sobol','iid','cartesian'],default='mixture');a.add_argument('--output',default='pilot.csv');args=a.parse_args();out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True);fields='temporal_rank_1e2 case d seed p pt slabs N Nval sampler method status spatial_rank coefficients aux_solves grid_nodes steps data_queries setup_seconds total_seconds relative_rms correction_relative initial_rms boundary_sample_max detail shared_seconds shared_data_requests provider_requests forcing_requests lift_requests initial_requests boundary_requests trace_requests source_rank operator_rank retained_si retained_oa min_oa_relative_singular source_seconds operator_seconds recovery_seconds training_residual_rms training_residual_relative trace_certification'.split();done=set()
    if out.exists():
        old=json.loads(out.with_suffix('.json').read_text());assert old['args']==vars(args),'configuration mismatch';done={(r['case'],int(r['d']),int(r['seed'])) for r in csv.DictReader(out.open()) if r['method']==args.methods[-1]}
        # Only complete groups are retained on restart.
        rows=[r for r in csv.DictReader(out.open()) if (r['case'],int(r['d']),int(r['seed'])) in done];out.unlink()
        with out.open('w',newline='') as f:wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(rows)
    else:out.with_suffix('.json').write_text(json.dumps(dict(args=vars(args),python=platform.python_version(),numpy=np.__version__,suite='frozen-v1-combined-extension-v2'),indent=2))
    def emit(row):
        with out.open('a',newline='') as f:wr=csv.DictWriter(f,fieldnames=fields);f.tell()==0 and wr.writeheader();wr.writerow(row)
        print(row['case'],row['d'],row['method'],row['status'],row.get('relative_rms',''),flush=True)
    for d in args.dims:
        for case in args.cases:
            for seed in args.seeds:
                if (case,d,seed) not in done:run(PDE(d,case),args,seed,emit)
if __name__=='__main__':main()
