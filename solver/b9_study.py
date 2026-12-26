"""B9 frozen operator data + generic boundary-admissible bank.
Reference and validation values are accessed only after candidate construction.
A generic Fourier dictionary uses every axis/pair, not B9 interaction indices.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse,csv,itertools,json,time
from pathlib import Path
import numpy as np
from scipy import linalg as la
from scipy.special import betaincinv,logsumexp
from scipy.stats import qmc
from scipy.interpolate import BarycentricInterpolator
from scipy.integrate import solve_ivp
from framework import rms,time_grid,svd_basis,source_span,shifted
from run_combined import strong
from b9_data import B9

def sample(d,n,seed,operator=False):
    # Fixed equal mixture of uniform and mask-square, with optional derivative
    # components for training only (as in the preexisting B7 sampler).
    if operator:
        from b7_solver import sample as s
        return s(d,n,seed,'operator')
    U=qmc.Sobol(d+1,scramble=True,seed=seed).random_base2(int(np.ceil(np.log2(n))))[:n]
    x=2*betaincinv(3,3,U[:,1:])-1
    x[U[:,0]<.5]=2*U[U[:,0]<.5,1:]-1
    logp=np.log(np.maximum(15/8*(1-x*x)**2,1e-300)).sum(1)
    return x,np.exp(np.log(2)-np.logaddexp(0,logp))

def bank(d,kind='fourier',level=1):
    if kind=='fourier':
        # Frequencies and interactions are identical on all axes. The low
        # dictionary includes cos/sin pi and 2pi individually; all pair
        # products use first harmonics. Level 2 includes all pair combinations.
        m=[()]+[((i,k),) for i in range(d) for k in range(4)]
        m += [((i,k),(j,l)) for i,j in itertools.combinations(range(d),2)
              for k in range(2*level) for l in range(2*level)]
        return m
    # Independent sparse polynomial Galerkin (total degree <= 4).
    m=[()]
    for size in range(1,min(4,d)+1):
        for axes in itertools.combinations(range(d),size):
            for deg in itertools.product(range(1,5),repeat=size):
                if sum(deg)<=4:m.append(tuple(zip(axes,deg)))
    return m

def dictionary(op,x,modes,kind='fourier'):
    n,d=x.shape
    # Interior-only formulas. The boundary value is exactly zero analytically
    # because every trial function contains the full polynomial mask.
    diag,off,k,c=op(x);M=B9.mask(x);q=-2*x/(1-x*x);q2=-2/(1-x*x)
    k=k-2*(diag*q+off*np.roll(q,-1,axis=1)+np.roll(off*q,1,axis=1))
    # Derive L(M) / M. Original drift-div(A) = k + 2 A q.
    Aq=diag*q+off*np.roll(q,-1,axis=1)+np.roll(off*q,1,axis=1)
    LM=-(diag*q2).sum(1)-2*(off*q*np.roll(q,-1,axis=1)).sum(1)+((k+2*Aq)*q).sum(1)+c
    if kind=='fourier':
        val=[];der=[];sec=[]
        for a in [np.pi,2*np.pi]:
            co=np.cos(a*x);si=np.sin(a*x)
            val.extend([co,si]);der.extend([-a*si,a*co]);sec.extend([-a*a*co,-a*a*si])
    else:
        from numpy.polynomial.legendre import legval,legder
        val=[];der=[];sec=[]
        for j in range(5):
            v=np.eye(5)[j];val.append(legval(x,v));der.append(legval(x,legder(v)));sec.append(legval(x,legder(v,2)))
    V=np.empty((n,len(modes)));L=np.empty_like(V)
    for j,mode in enumerate(modes):
        h=np.ones(n)
        for i,a in mode:h*=val[a][:,i]
        ell=LM*h
        for i,a in mode:
            other=np.ones(n)
            for u,b in mode:
                if u!=i:other*=val[b][:,u]
            ell+=other*(-diag[:,i]*sec[a][:,i]+k[:,i]*der[a][:,i])
        for (i,a),(u,b) in itertools.combinations(mode,2):
            if u==i+1 or (i==0 and u==d-1):
                e=i if u==i+1 else u; other=np.ones(n)
                for v,g in mode:
                    if v not in (i,u):other*=val[g][:,v]
                ell-=2*off[:,e]*other*der[a][:,i]*der[b][:,u]
        V[:,j]=M*h;L[:,j]=M*ell
    return V,L

def product_features(op,x,modes,V,L,U,degree):
    """Generic nonlinear products of data-derived normalized action modes.
    Every product is multiplied by the same exact boundary mask; all spatial
    actions use analytic chain/product rules, not finite difference of a fit.
    """
    n,d=x.shape;M=B9.mask(x);diag,off,_,_=op(x)
    H=(V@U)/M[:,None];W=(L@U)/M[:,None];LM=L[:,0]/M
    val=[];der=[]
    for a in (np.pi,2*np.pi):
        co=np.cos(a*x);si=np.sin(a*x)
        val.extend([co,si]);der.extend([-a*si,a*co])
    G=np.zeros((n,d,U.shape[1]))
    for j,mode in enumerate(modes):
        for i,k in mode:
            prod=der[k][:,i].copy()
            for u,l in mode:
                if u!=i:prod*=val[l][:,u]
            G[:,i,:]+=prod[:,None]*U[j]
    AG=diag[:,:,None]*G+off[:,:,None]*np.roll(G,-1,axis=1)+np.roll(off[:,:,None]*G,1,axis=1)
    Q=np.einsum('ndi,ndj->nij',G,AG)
    terms=[z for k in range(2,degree+1) for z in itertools.combinations_with_replacement(range(U.shape[1]),k)]
    out=np.empty((n,len(terms)));act=np.empty_like(out)
    for j,term in enumerate(terms):
        ph=np.prod(H[:,term],axis=1);ell=LM*ph
        for i,a in enumerate(term):
            other=np.prod(H[:,[b for k,b in enumerate(term) if k!=i]],axis=1)
            ell+=(W[:,a]-LM*H[:,a])*other
        for i,k in itertools.combinations(range(len(term)),2):
            other=np.prod(H[:,[b for l,b in enumerate(term) if l not in (i,k)]],axis=1)
            ell-=2*Q[:,term[i],term[k]]*other
        out[:,j]=M*ph;act[:,j]=M*ell
    return np.column_stack([V,out]),np.column_stack([L,act])

def data_product_bank(op,x,w,modes,V,L,F,nmodes,degree,shift_factor=1.0):
    # Using physical source snapshots (not normalized singular directions),
    # derive compact centered spatial profiles from one shifted action.
    T=svd_basis(V,L,w,V.shape[1],.03,1e-11)
    A,D=V@T,L@T
    B,_,_=shifted(A,D,w,F,[shift_factor*x.shape[1]],1)
    U=T@B
    M=V[:,0];Q=V@U
    U[0]-=(M*w)@Q/np.sum(w*M*M)
    q=V@U;_,ss,R=la.svd(q*np.sqrt(w/len(w))[:,None],full_matrices=False)
    r=min(nmodes,int(np.sum(ss>ss[0]*1e-8)))
    U=U@R[:r].T/ss[:r]
    V2,L2=product_features(op,x,modes,V,L,U,degree)
    return V2,L2,U

def project_recover(V,L,w,F,t):
    # Standard weighted Galerkin semidiscretization, high-order Radau.
    sw=np.sqrt(w/len(w))
    P=la.pinv(V*sw[:,None],rtol=1e-11)
    H=P@(L*sw[:,None])
    ts=(1-np.cos(np.linspace(0,np.pi,33)))/2
    q=BarycentricInterpolator(ts,P@(F(ts)*sw[:,None]),axis=1)
    sol=solve_ivp(lambda tt,z:q(tt)-H@z,(0,1),np.zeros(V.shape[1]),method='Radau',
                  jac=-H,t_eval=t,rtol=1e-8,atol=1e-10)
    if not sol.success: raise RuntimeError(sol.message)
    return sol.y,q(t)-H@sol.y

def run(d,seed,n,nv,rank,level,pt,slabs,method,operator_sampling=False,products=0,product_degree=3,validation_offset=19001,product_shift_factor=1.0):
    wall=time.perf_counter();cpu=time.process_time()
    p=B9(d);x,w=sample(d,n,seed,operator_sampling);t,wt=time_grid(48)
    kind='poly' if method=='poly-galerkin' else 'fourier'
    modes=bank(d,kind,level)
    if len(modes)>min(n//2,2200):raise ValueError('bank exceeds pilot limit')
    V,L=dictionary(p.operator,x,modes,kind)
    Fnodes=(1-np.cos(np.linspace(0,np.pi,33)))/2
    Fraw=p.forcing(x,Fnodes)
    F=BarycentricInterpolator(Fnodes,Fraw,axis=1)
    U=None
    if products and kind=='fourier':
        V,L,U=data_product_bank(p.operator,x,w,modes,V,L,Fraw,products,product_degree,product_shift_factor)
    # Train-only source span and common full graph-conditioned work bank.
    T=svd_basis(V,L,w,V.shape[1],.03,1e-11)
    A,D=V@T,L@T
    source,_,_=source_span(Fraw,w,tol=1e-8)
    sw=np.sqrt(w/len(w));B0=la.lstsq(A*sw[:,None],source*sw[:,None],cond=1e-11)[0]
    aux=0.;counts=0;shifts=(.25*d,1.*d,4.*d)
    if method in ('raw','poly-galerkin','full-galerkin'): B=np.eye(A.shape[1])
    elif method=='zero': B=B0
    else:
        powers=1 if method in ('single','many-single') else 4
        sh=np.geomspace(shifts[0],shifts[-1],12) if method=='many-single' else shifts
        B,aux,_=shifted(A,D,w,source,sh,powers,'power');B=np.column_stack([B0,B]);counts=len(sh)*powers*source.shape[1]
    graph=0. if method=='repeated-value' else .03
    cap=A.shape[1] if method in ('poly-galerkin','full-galerkin') else rank
    C=T@B@svd_basis(A@B,D@B,w,cap,graph,1e-10)
    AA,DD=V@C,L@C
    setup=time.perf_counter()-wall;st=time.perf_counter()
    if method in ('poly-galerkin','full-galerkin','repeated-galerkin'):
        Z,DZ=project_recover(AA,DD,w,F,t)
    else:Z,DZ,_,_=strong(AA,DD,w,F,t,pt,slabs,np.zeros(C.shape[1]))
    recovery=time.perf_counter()-st;solve_wall=time.perf_counter()-wall;solve_cpu=time.process_time()-cpu
    # Held-out reference and point selection are after training/recovery, and
    # never determine the bank, poles, rank, compression or time discretization.
    xv,wv=sample(d,nv,seed+validation_offset);Y=p.reference(xv,t);Fv=p.forcing(xv,t)
    Vv,Lv=dictionary(p.operator,xv,modes,kind)
    if U is not None: Vv,Lv=product_features(p.operator,xv,modes,Vv,Lv,U,product_degree)
    P=Vv@C;E=P@Z-Y
    wt2=np.sqrt(wv/len(wv));coef=la.lstsq(P*wt2[:,None],Y*wt2[:,None],cond=1e-11)[0]
    err=rms(E,wv,wt)/rms(Y,wv,wt);res=rms(P@DZ+Lv@C@Z-Fv,wv,wt)/rms(Fv,wv,wt)
    row=dict(benchmark='B9',d=d,seed=seed,method=method,rank_cap=rank,rank=C.shape[1],
      raw_candidates=V.shape[1],product_modes=0 if U is None else U.shape[1],product_degree=product_degree,product_shift_factor=product_shift_factor,validation_offset=validation_offset,raw_rank=A.shape[1],source_rank=source.shape[1],points=n,validation=nv,
      level=level,pt=pt,slabs=slabs,sampler='derivative mixture' if operator_sampling else 'uniform-mask mixture',
      relative_rms=err,projection=rms(P@coef-Y,wv,wt)/rms(Y,wv,wt),
      residual_relative=res,sample_ref_norm=rms(Y,wv,wt),lift_relative=1.,
      ess_solution_density=float((wv*B9.mask(xv)**2).sum()**2/np.sum((wv*B9.mask(xv)**2)**2)),
      train_aux_defect=aux,shift_rhs_count=counts,setup_wall=setup,recovery_wall=recovery,
      solve_wall=solve_wall,solve_cpu=solve_cpu,validation_wall=time.perf_counter()-wall-solve_wall,status='ok' if np.isfinite(err) and err<1e6 else 'numerical_failure')
    return row

def main():
    import subprocess,sys,psutil
    p=argparse.ArgumentParser()
    p.add_argument('--dims',nargs='+',type=int,default=[8]);p.add_argument('--seeds',nargs='+',type=int,default=[314])
    p.add_argument('--methods',nargs='+',choices=['raw','zero','single','many-single','repeated','repeated-value','repeated-galerkin','poly-galerkin','full-galerkin'],default=['raw','zero','single','repeated'])
    p.add_argument('--ranks',nargs='+',type=int,default=[32,64]);p.add_argument('--points',type=int,default=2048);p.add_argument('--validation',type=int,default=4096)
    p.add_argument('--level',type=int,choices=[1,2],default=1);p.add_argument('--pt',type=int,default=6);p.add_argument('--slabs',type=int,default=16);p.add_argument('--operator-sampling',action='store_true')
    p.add_argument('--products',type=int,default=0);p.add_argument('--product-degree',type=int,choices=[2,3,4,5],default=3);p.add_argument('--validation-offset',type=int,default=19001);p.add_argument('--product-shift-factor',type=float,default=1.0)
    p.add_argument('--timeout',type=float,default=600);p.add_argument('--memory-gb',type=float,default=4);p.add_argument('--output',default='results/b9_pilot');p.add_argument('--worker',nargs=2);a=p.parse_args()
    if not np.isfinite(a.product_shift_factor) or a.product_shift_factor<=0:p.error('product shift factor must be positive')
    if a.worker:
        params=json.loads(a.worker[0]);r=run(**params);Path(a.worker[1]).write_text(json.dumps(r));print(r,flush=True);return
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    jobs=[dict(d=d,seed=s,n=a.points,nv=a.validation,rank=r,level=a.level,pt=a.pt,slabs=a.slabs,method=m,operator_sampling=a.operator_sampling,products=a.products,product_degree=a.product_degree,validation_offset=a.validation_offset,product_shift_factor=a.product_shift_factor) for d in a.dims for s in a.seeds for m in a.methods for r in (a.ranks[:1] if m in ('poly-galerkin','full-galerkin') else a.ranks)]
    plan=out/'plan.json'
    if plan.exists() and json.loads(plan.read_text())!=jobs:raise ValueError('existing plan differs')
    plan.write_text(json.dumps(jobs,indent=2));rows=[]
    for ix,j in enumerate(jobs):
        f=out/(str(ix)+'.json')
        if not f.exists():
            tmp=f.with_suffix('.tmp');st=time.perf_counter();peak=0;reason=None
            with (out/(str(ix)+'.log')).open('w') as log:
                q=subprocess.Popen([sys.executable,__file__,'--worker',json.dumps(j),str(tmp)],stdout=log,stderr=subprocess.STDOUT)
                proc=psutil.Process(q.pid)
                while q.poll() is None:
                    try:peak=max(peak,proc.memory_info().rss)
                    except psutil.NoSuchProcess:pass
                    if peak>a.memory_gb*2**30:reason='memory_limit'
                    if time.perf_counter()-st>a.timeout:reason='timeout'
                    if reason:q.kill();break
                    time.sleep(.05)
                q.wait()
            row=json.loads(tmp.read_text()) if tmp.exists() and q.returncode==0 else {**j,'status':reason or 'failed'}
            row['peak_rss_mib']=peak/2**20;row['process_wall']=time.perf_counter()-st
            f.write_text(json.dumps(row))
            if tmp.exists():tmp.unlink()
        rows.append(json.loads(f.read_text()));fields=list(dict.fromkeys(k for r in rows for k in r))
        with (out/'all_records.csv').open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows)
        print(ix+1,len(jobs),j['d'],j['seed'],j['method'],j['rank'],rows[-1].get('relative_rms'),rows[-1]['status'],flush=True)
if __name__=='__main__':main()
