"""Frozen problem adapters and structure-specific shifted-action providers."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import time
import numpy as np
from scipy import linalg as la
from scipy.interpolate import BarycentricInterpolator
from benchmarks import PDE,CASES,sample,spatial_modes
from run_combined import pool
from framework import *
from combined_space import source_space,operator_space,join_spaces
import resolvent_study as r6
from b6_reference import B6
import b7_solver as r7
from b7_moment import MomentQuadrature
from b8_data import Data,prepare
from block_auxiliary import Block
import direct_actions as r8

def memo(fn):
    cache=[]
    def get():
        if not cache:cache.append(fn())
        return cache[0]
    return get
def tsnap(n=33):return (1-np.cos(np.pi*np.arange(n)/(n-1)))/2
def mode_list(d,p):
    return [()]+[((i,k),) for i in range(d) for k in range(2,p+2)]+[((i,k+1),(i+1,h+1)) for i in range(0,d-1,2) for k in range(1,p) for h in range(1,p-k+1)]
def original_bank(P,degree,extended):
    modes=mode_list(P.d,degree)
    if not extended:return modes
    # Generic contiguous three-axis interactions; no hidden provider modes used.
    if P.case=='nonseparable':
        modes += [((i,k),(i+1,h),(i+2,l)) for i in range(P.d-2) for k in [2,3] for h in [2,3] for l in [2,3]]
    if P.case=='nonsmooth':
        # Detect the dominant non-ground-sine IC variation with data-only probes.
        x=np.zeros((P.d*2,P.d));ids=np.repeat(np.arange(P.d),2);x[np.arange(len(x)),ids]=np.tile([-.47,.31],P.d)
        base=np.prod(np.sqrt(2)*np.cos(np.pi*x/2),axis=1);u=P.initial_x(x)/base
        g=P.initial_x(np.zeros((1,P.d)))[0]/np.sqrt(2.)**P.d
        axis=int(np.argmax(np.max(abs(u.reshape(P.d,2)-g),axis=1)))
        modes += [((axis,k),) for k in range(degree+2,257)]
    return modes
def sine_candidate(P,x,w,xv,xb,degree,kind='standard'):
    m=original_bank(P,degree,kind=='extended')
    if len(m)>1800:raise ResourceWarning('auxiliary dictionary limit; use a larger local run or adaptive bank')
    V,L=spatial_modes(x,m,P.A,P.b,P.c);Vv,Lv=spatial_modes(xv,m,P.A,P.b,P.c);Vb,_=spatial_modes(xb,m,P.A,P.b,P.c)
    return V,L,Vv,Lv,Vb
def original(a,b,d,seed):
    st=time.perf_counter();P=PDE(d,CASES[b-1]);x,w=sample(d,a.points,seed);xv,wv=sample(d,a.validation,seed+9999);xb=faces(d,seed+248)
    t,wt=time_grid(a.validation_time);Gv,Gop=P.lift_matrix(xv,t);Fv=P.forcing_matrix(xv,t)-Gop;u0=P.initial_x(x)-P.lift_matrix(x,[0])[0][:,0];iv=P.initial_x(xv)-Gv[:,0]
    # For smooth cases frozen lift enforces initial trace; avoid numerical projection of roundoff.
    if P.case!='nonsmooth':u0=np.zeros_like(u0);iv=np.zeros_like(iv)
    F=lambda tt:P.forcing_matrix(x,tt)-P.lift_matrix(x,tt)[1]
    ctx=DataContext('B'+str(b),d,seed,w,wv,t,wt,F,Fv,Gv,u0,iv,memo(lambda:P.exact_matrix(xv,t)),len(x),len(xv),'original mixture')
    V,L,Vv,Lv,Vb=sine_candidate(P,x,w,xv,xb,a.degree)
    standard=Candidate('structured',V,L,Vv,Lv,Vb,'original sine bank',graph=0.,tol=1e-10,meta={'auxiliary_seconds':time.perf_counter()-st,'operator_actions':'analytic sine'})
    yield ctx,standard,standard.V.shape[1],['strong','galerkin'] if a.galerkin else ['strong']
    if a.legacy:
        # Original combined SI/OA V2 available for the primary 8D ablation;
        # run original algorithm with its own exact trace and residual bookkeeping.
        yield ctx,('legacy',P),None,[]
    st=time.perf_counter()
    V,L,Vv,Lv,Vb=sine_candidate(P,x,w,xv,xb,a.degree,'extended')
    # Stable graph-conditioned working bank. This is not supplied exact mode data.
    T=svd_basis(V,L,w,V.shape[1],.03,1e-11,True);V,L,Vv,Lv,Vb=(z@T for z in (V,L,Vv,Lv,Vb))
    S=F(tsnap());Sv=P.forcing_matrix(xv,tsnap())-P.lift_matrix(xv,tsnap())[1]
    if P.case=='nonsmooth':S=u0[:,None];Sv=iv[:,None]
    S,Sv,_=source_span(S,w,Sv,1e-9)
    shifts=[1.,4.,16.,64.,256.,1024.] if P.case!='nonsmooth' else [1.,8.,64.,512.,4096.,32768.]
    # Include a projected source anchor in each space; retain common projection for B5 initial data.
    ss=np.sqrt(w/len(w));B0=la.lstsq(V*ss[:,None],S*ss[:,None],cond=1e-12)[0]
    base_time=time.perf_counter()-st
    for m,sh,powr in [('single',shifts,1),('repeated',shifts,4)]+([('many-single',list(np.geomspace(shifts[0],shifts[-1],24)),1)] if a.many else []):
        st=time.perf_counter();B,dtr,dva=shifted(V,L,w,S,sh,powr,'power',Sv,Vv,Lv,wv);B=np.column_stack([B0,B]);X=[z@B for z in (V,L,Vv,Lv,Vb)]
        c=Candidate(m,*X,'sampled sine shifted LS (generic adjacent triple / IC-axis enrichment where applicable)',graph=.03,tol=1e-10,meta={'auxiliary_seconds':base_time+time.perf_counter()-st,'shift_count':len(sh),'powers':powr,'source_rank':S.shape[1],'train_aux_defect':dtr,'heldout_aux_defect':dva,'operator_actions':'analytic sine'})
        for cap in sorted(set([a.rank,a.high_rank] if m=='repeated' else [a.rank])):
            yield ctx,c,cap,['strong']+(['galerkin'] if a.galerkin and m=='repeated' and cap==a.rank else [])

def b6(a,d,seed):
    P=B6(d);st=time.perf_counter()
    # Freeze prior operator-aware sampler at 32D and masked otherwise; 8D uses
    # the original transport sampler from earlier B6 refinement.
    sampler=r6.transport_sample if d<=8 else r6.operator_aware_sample if d==32 else r6.masked_transport_sample
    x,w=sampler(P,a.points,seed);xv,wv=sampler(P,a.validation,seed+9999);xb=faces(d,seed+248)
    t,wt=time_grid(a.validation_time);Gv,LGv=P.lift_matrix(xv,t);G,LG=P.lift_matrix(x,[0.]);F=lambda tt:np.broadcast_to(-LG,(len(x),len(tt)))
    true,corr=P.true_norms(t,wt);ctx=DataContext('B6',d,seed,w,wv,t,wt,F,-LGv,Gv,np.zeros(len(x)),np.zeros(len(xv)),memo(lambda:P.exact_matrix(xv,t,nx=2401,nq=64)),len(x),len(xv),sampler.__name__,true,corr/true)
    if a.baseline and d<=16:
        V,L=pool(P,x,a.degree,'sine');Vv,Lv=pool(P,xv,a.degree,'sine');Vb,_=pool(P,xb,a.degree,'sine')
        yield ctx,Candidate('structured',V,L,Vv,Lv,Vb,'standard sine',graph=0.,meta={'auxiliary_seconds':time.perf_counter()-st}),V.shape[1],['strong']
    st=time.perf_counter();s,ws=r6.quadrature(a.b6_quad);co=r6.factor_coefficients(P,a.b6_nodes,s);raw=r6.raw_values(P,x,co);rawv=r6.raw_values(P,xv,co);rawb=r6.raw_values(P,xb,co);elapsed=time.perf_counter()-st
    shifts=[2.,8.,32.,128.,512.,2048.]
    for name,sh,powr in [('single',shifts,1),('repeated',shifts,18)]+([('many-single',list(np.geomspace(2,2048,108)),1)] if a.many else []):
        st=time.perf_counter();W,labels=r6.rational_weights(s,ws,sh,powr,'cayley');V,L=r6.values(raw,W);Vv,Lv=r6.values(rawv,W);Vb,_=r6.values(rawb,W);de=r6.defects(Vv,Lv,labels,wv,'cayley')
        def ev(C,W=W):
            x,l=r6.transformed(raw,W,C);y,lv=r6.transformed(rawv,W,C);b,_=r6.transformed(rawb,W,C);return x,l,y,lv,b
        c=Candidate(name,V,L,Vv,Lv,Vb,'direct separable 1D Laplace/Cayley',graph=.03,tol=1e-11,evaluator=ev,meta={'auxiliary_seconds':elapsed+time.perf_counter()-st,'shift_count':len(sh),'powers':powr,'source_rank':1,'heldout_aux_defect':float(np.max(de)),'operator_actions':'independently differentiated Chebyshev'})
        for cap in sorted(set([a.rank,a.high_rank] if name=='repeated' else [a.rank])):
            yield ctx,c,cap,['strong']+(['galerkin'] if a.galerkin and name=='repeated' and cap==a.rank else [])
def b7(a,d,seed):
    st=time.perf_counter();P=r7.B7(d);D=r7.RidgeDictionary(P,a.b7_spacing,7);x,w=r7.tilted_sample(d,a.points,seed);xv,wv=r7.tilted_sample(d,a.validation,seed+9999);xb=faces(d,seed+248);t,wt=time_grid(a.validation_time);Fv=P.forcing_provider(xv)(t)
    Y=memo(lambda:P.reference(xv,t));refnorm=r7.exact_norm(d,t,wt,1024);Vv0,Lv0=D.eval(xv);Vb0,_=D.eval(xb)
    if a.baseline and d<=16:
        S=r7.SineDictionary(P,a.degree);V,L=S.eval(x);Vv,Lv=S.eval(xv);Vb,_=S.eval(xb)
        ctx=DataContext('B7',d,seed,w,wv,t,wt,P.forcing_provider(x),Fv,np.zeros_like(Fv),np.zeros(len(x)),np.zeros(len(xv)),Y,len(x),len(xv),'tilted',refnorm,1.)
        yield ctx,Candidate('structured',V,L,Vv,Lv,Vb,'standard sine full variable operator',graph=0.,meta={'auxiliary_seconds':time.perf_counter()-st}),V.shape[1],['strong']
    st=time.perf_counter();Q=MomentQuadrature(d,a.b7_nodes)
    V0,L0=Q.dictionary(D);A,_=r7.select_basis(V0,L0,Q.w,.03,1e-10,D.size,normalize=False)
    V,L=V0@A,L0@A;Vv,Lv=Vv0@A,Lv0@A
    S,SC,ts,_=r7.source_snapshots(Q.forcing,Q.w,1e-8);Sv=P.forcing_provider(xv)(ts)@SC
    ctx=DataContext('B7',d,seed,Q.w,wv,t,wt,Q.forcing,Fv,np.zeros_like(Fv),np.zeros(len(V)),np.zeros(len(xv)),Y,len(Q.w),len(xv),'deterministic moment assembly / tilted validation',refnorm,1.)
    elapsed=time.perf_counter()-st;mu=.6*d*np.pi**2/4;shifts=list(mu*np.array([.125,1,8]))
    for name,sh,powr in [('single',shifts,1),('repeated',shifts,4)]+([('many-single',list(mu*np.geomspace(.125,8,12)),1)] if a.many else []):
        st=time.perf_counter();B,defs=r7.shifted_blocks(V,L,Q.w,S,Sv,Vv,Lv,sh,powr)
        de=[la.norm(e*np.sqrt(wv[:,None]/len(wv)))/max(la.norm(rhs*np.sqrt(wv[:,None]/len(wv))),1e-300) for _,e,_,rhs in defs]
        U=A@B;X=[V0@U,L0@U,Vv0@U,Lv0@U,Vb0@U]
        def det(C,Z,U=U):
            e,n=r7.deterministic_ridge_error(D,U@C@Z,t,wt,d,512);e2,n2=r7.deterministic_ridge_error(D,U@C@Z,t,wt,d,1024)
            return {'deterministic_rms':e2,'deterministic_diff':abs(e2-e),'deterministic_ref_norm':n2}
        c=Candidate(name,*X,'coefficient-aligned ridge / deterministic conditional moments',graph=.03,tol=1e-10,normalize=True,independent_error=det,meta={'auxiliary_seconds':elapsed+time.perf_counter()-st,'shift_count':len(sh),'powers':powr,'source_rank':S.shape[1],'heldout_aux_defect':max(de),'negative_gram_fraction':Q.negative_fraction})
        for cap in sorted(set([a.rank,a.high_rank] if name=='repeated' else [a.rank])):
            yield ctx,c,cap,['strong']+(['galerkin'] if a.galerkin and name=='repeated' and cap==a.rank else [])
def b8(a,d,seed):
    P=Data(d);st=time.perf_counter();x,w=r8.focused_sample(P,a.points,seed);xv,wv=r8.focused_sample(P,a.validation,seed+9999);xb=faces(d,seed+248)
    t,wt=time_grid(a.validation_time);dr,_=prepare(P,x);dv,rv=prepare(P,xv);Gv,Fv=dv(t);ts=tsnap();_,F=dr(ts);fi=BarycentricInterpolator(ts,F,axis=1)
    ctx=DataContext('B8',d,seed,w,wv,t,wt,fi,Fv,Gv,np.zeros(len(x)),np.zeros(len(xv)),memo(lambda:rv(t)),len(x),len(xv),'focused block-product')
    # Same standard sine bank with full spatially variable drift. Exact action
    # uses constant-diffusion/zero drift sine result plus drift via product rule.
    if a.baseline and d<=16:
        from b8_data import Q,K
        M=np.kron(np.eye(d//2),Q)/2;k=np.resize(K,d);m=mode_list(d,a.degree)
        def evals(x):
            V,L=spatial_modes(x,m,M,np.zeros(d),-k.sum())
            for j,mode in enumerate(m):
                kk=np.ones(d)
                for i,h in mode:kk[i]=h
                th=np.pi/2*(x+1)*kk;z=np.sqrt(2)*np.sin(th);dz=np.sqrt(2)*np.cos(th)*np.pi/2*kk
                p=np.ones(len(x));g=p*0
                for i in range(d):g=g*z[:,i]-p*k[i]*x[:,i]*dz[:,i];p*=z[:,i]
                L[:,j]+=g
            return V,L
        V,L=evals(x);Vv,Lv=evals(xv);Vb,_=evals(xb)
        yield ctx,Candidate('structured',V,L,Vv,Lv,Vb,'standard sine full OU operator',graph=0.,meta={'auxiliary_seconds':time.perf_counter()-st}),V.shape[1],['strong']
    st=time.perf_counter();B=Block(a.b8_degree if d<=8 else a.b8_high_degree);tt=tsnap(a.b8_sources if d<=8 else a.b8_high_sources);shifts=np.array([1.,8.,64.])*max(1.,P.J*max(0.,B.eig.real.min()))
    C,A,labels,ns=r8.build(P,B,tt,shifts,4,a.b8_quad if d<=8 else a.b8_high_quad)
    V,L=r8.evaluate(P,B,C,A,x);Vv,Lv=r8.evaluate(P,B,C,A,xv);Vb,_=r8.evaluate(P,B,C,A,xb);nr=len(labels);Fraw=r8.raw_sources(P,xv,tt);ds=r8.defects(Vv,Lv,Fraw,wv,shifts,4);elapsed=time.perf_counter()-st
    for name,p in [('single',1),('repeated',4)]:
        ix=np.concatenate([np.arange(j*4*nr,(j*4+p)*nr) for j in range(len(shifts))]);X=[z[:,ix] for z in (V,L,Vv,Lv,Vb)]
        c=Candidate(name,*X,'direct 2D block Laplace resolvent',graph=.05/(1+.05*d),tol=1e-11,meta={'auxiliary_seconds':elapsed,'shift_count':len(shifts),'powers':p,'source_rank':nr,'heldout_aux_defect':max(ds[::4] if p==1 else ds),'operator_actions':'independently differentiated Chebyshev','laplace_nodes':ns})
        for cap in sorted(set([a.rank,a.high_rank] if name=='repeated' else [a.rank])):
            yield ctx,c,cap,['strong']+(['galerkin'] if a.galerkin and name=='repeated' and cap==a.rank else [])
    if a.many:
        st=time.perf_counter();sh=np.geomspace(shifts[0],shifts[-1],12);Cc,Ac,labs,ns=r8.build(P,B,tt,sh,1,a.b8_quad if d<=8 else a.b8_high_quad)
        V,L=r8.evaluate(P,B,Cc,Ac,x);Vv,Lv=r8.evaluate(P,B,Cc,Ac,xv);Vb,_=r8.evaluate(P,B,Cc,Ac,xb)
        c=Candidate('many-single',V,L,Vv,Lv,Vb,'direct 2D block Laplace resolvent',graph=.05/(1+.05*d),tol=1e-11,meta={'auxiliary_seconds':time.perf_counter()-st,'shift_count':12,'powers':1,'source_rank':len(labs),'heldout_aux_defect':max(r8.defects(Vv,Lv,Fraw,wv,sh,1))})
        yield ctx,c,a.rank,['strong']
