"""Independent initial-data rational-resolvent enrichment pilot.
Uses frozen V2 strong solver. Only reference diagnostics access the exact solution.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,time,json,csv
from pathlib import Path
import numpy as np
from scipy import linalg as la
from scipy.special import roots_legendre,gammaln,eval_laguerre
from scipy.fft import dct
from numpy.polynomial.chebyshev import chebvander,chebder
from b6_reference import B6,transport_sample
from run_combined import strong

def cheb_operator(n,k,b):
    x=np.cos(np.pi*np.arange(n+1)/n)
    c=(-1.)**np.arange(n+1);c[[0,-1]]*=2
    dx=x[:,None]-x[None,:]
    D=np.divide(c[:,None]/c[None,:],dx,out=np.zeros_like(dx),where=dx!=0)
    D-=np.diag(D.sum(axis=1))
    return x,(-k*(D@D)+b*D)[1:-1,1:-1]

def factor_coefficients(P,n,s):
    """Numerical 1D semigroup actions of the given IC, not reference samples."""
    out=[]
    for i in range(min(2,P.d)):
        grid,L=cheb_operator(n,P.k,P.b[i])
        g=(1-grid*grid)*np.exp(-.5*((grid-P.m[i])/P.s)**2)/P.norm[i]
        y=g[1:-1].copy();V=np.zeros((n+1,len(s)));old=0.
        for j,t in enumerate(s):
            y=la.expm(-(t-old)*L)@y
            V[1:-1,j]=y;old=t
        C=dct(V,type=1,axis=0)/n;C[[0,-1]]*=.5
        out.append((C,chebder(C,axis=0),chebder(C,m=2,axis=0)))
    return out

def cp_actions(P,x,coefs):
    """Product values and independently differentiated global operator actions."""
    N=len(x);J=coefs[0][0].shape[1];val=np.ones((N,J));op=np.zeros_like(val)
    for i in range(P.d):
        C,C1,C2=coefs[i%2]
        v=chebvander(x[:,i],len(C)-1)@C
        l=-P.k*(chebvander(x[:,i],len(C2)-1)@C2)+P.b[i]*(chebvander(x[:,i],len(C1)-1)@C1)
        op=op*v+val*l;val*=v
    return val,op

def quadrature(order):
    cuts=[0,.0001,.0005,.002,.008,.025,.07,.17,.4,.8,1.5,3,6,10,16,24]
    z,w=roots_legendre(order);s=[];wt=[]
    for a,b in zip(cuts[:-1],cuts[1:]):
        s.extend(a+(b-a)*(z+1)/2);wt.extend((b-a)*w/2)
    return np.array(s),np.array(wt)

def rational_weights(s,wt,shifts,m,kernel):
    cols=[];labels=[]
    for shift in shifts:
        for j in range(1,m+1):
            if kernel=='power':
                cols.append(wt*np.exp(j*np.log(shift)+(j-1)*np.log(s)-shift*s-gammaln(j)))
            else:
                cols.append(wt*shift*np.exp(-shift*s)*eval_laguerre(j-1,2*shift*s))
            labels.append((shift,j))
    return np.column_stack(cols),labels

def raw_values(P,x,coefs):
    v,l=cp_actions(P,x,coefs)
    G,Gop=P.lift_matrix(x,np.array([0.]))
    return v,l,G,Gop

def values(raw,W):
    v,l,G,Gop=raw
    return np.hstack([G,v@W]),np.hstack([Gop,l@W])

def transformed(raw,W,C):
    # Combine coefficient weights before the product-snapshot evaluation;
    # the raw resolvent columns can be almost parallel.
    v,l,G,Gop=raw
    wc=np.asarray(W.astype(np.longdouble)@C[1:].astype(np.longdouble),dtype=float)
    cc=np.asarray(C[0].astype(np.longdouble)+np.sum(wc.astype(np.longdouble),axis=0),dtype=float)
    return (v-G)@wc+G*cc,(l-Gop)@wc+Gop*cc

def masked_transport_sample(P,n,seed,query=None):
    """Data-only, dimension-aware proposal; piecewise-constant normalized densities.
    Uniform mixture component guarantees support; weights target uniform measure.
    """
    from scipy.special import logsumexp
    from scipy.stats import qmc
    # More times near zero, where the localized profile carries most mass.
    times=np.r_[0,.01,.025,.05,.08,.12,.18,.25,.35,.5,.7,1.]
    edges=np.linspace(-1,1,4097);mid=(edges[:-1]+edges[1:])/2;dx=edges[1]-edges[0]
    types=min(2,P.d);dens=np.empty((len(times),types,len(mid)));cdf=np.empty((len(times),types,len(edges)))
    for j,t in enumerate(times):
        for i in range(types):
            # Propagate the known Gaussian width/center, and enforce the given face mask.
            q=(1-mid*mid)**2*np.exp(-(mid-P.m[i]-P.b[i]*t)**2/(P.s**2+2*P.k*t))
            dens[j,i]=q/(dx*q.sum())
            cdf[j,i]=np.r_[0,np.cumsum(dens[j,i]*dx)];cdf[j,i,-1]=1.
    if query is None:
        u=qmc.Sobol(P.d+1,scramble=True,seed=seed).random_base2(int(np.ceil(np.log2(n))))[:n]
        # Equal mixture weights, including uniform component.
        choice=np.minimum(((len(times)+1)*u[:,0]).astype(int),len(times))
        x=2*u[:,1:]-1
        for j in range(len(times)):
            ids=choice==j+1
            for i in range(P.d):
                x[ids,i]=np.interp(u[ids,i+1],cdf[j,i%types],edges)
    else:
        x=query;n=len(x)
    bins=np.clip(((x+1)/dx).astype(int),0,len(mid)-1)
    logs=np.zeros((len(times)+1,n))
    for j in range(len(times)):
        for i in range(P.d):
            logs[j+1]+=np.log(np.maximum(2*dens[j,i%types,bins[:,i]],1e-300))
    return x,np.exp(np.log(len(times)+1)-logsumexp(logs,axis=0))

def hybrid_sample(P,n,seed):
    """Equal mixture of broad transport and mask-adjusted proposals."""
    from scipy.special import ndtr,logsumexp
    if n%2:raise ValueError('hybrid sampler requires even N')
    a,_=transport_sample(P,n//2,seed);b,_=masked_transport_sample(P,n//2,seed+17)
    x=np.vstack([a,b]);_,wm=masked_transport_sample(P,n,seed,query=x)
    logs=[np.zeros(n)]
    for t in np.linspace(0,1,5):
        center=P.m+t*P.b;sig=np.sqrt((P.s**2+2*P.k*t)/2)
        width=ndtr((1-center)/sig)-ndtr((-1-center)/sig)
        z=(x-center)/sig
        logs.append(np.sum(np.log(2/(np.sqrt(2*np.pi)*sig*width))-.5*z*z,axis=1))
    wo=np.exp(np.log(6)-logsumexp(logs,axis=0))
    return x,2/(1/wo+1/wm)

def operator_aware_sample(P,n,seed):
    """Data-based product mixture with one derivative-biased coordinate.
    Only given drift, diffusion and initial factor data are used.
    """
    from scipy.stats import qmc
    from scipy.special import logsumexp
    ts=np.r_[0,.01,.025,.05,.08,.12,.18,.25,.35,.5,.7,1.]
    edges=np.linspace(-1,1,4097);mid=(edges[:-1]+edges[1:])/2;dx=edges[1]-edges[0]
    types=min(2,P.d);D=np.empty((len(ts),types,2,len(mid)));CDF=np.empty((len(ts),types,2,len(edges)))
    for j,t in enumerate(ts):
        for i in range(types):
            s2=P.s**2+2*P.k*t;r=(mid-P.m[i]-P.b[i]*t)/s2;e=np.exp(-.5*r*r*s2);g=1-mid*mid
            q=g*e;qp=(-2*mid-g*r)*e;qpp=(-2+4*mid*r+g*(r*r-1/s2))*e
            op=-P.k*qpp+P.b[i]*qp
            val=q*q;der=op*op
            D[j,i,0]=val/(dx*val.sum())
            D[j,i,1]=.15*D[j,i,0]+.85*der/(dx*der.sum())
            CDF[j,i]=np.column_stack([np.zeros(2),np.cumsum(D[j,i]*dx,axis=1)])
            CDF[j,i,:,-1]=1
    u=qmc.Sobol(P.d+2,scramble=True,seed=seed).random_base2(int(np.ceil(np.log2(n))))[:n]
    # One uniform component and equally weighted value/derivative product
    # components at each time. A derivative component chooses an axis uniformly.
    choice=np.minimum(( (2*len(ts)+1)*u[:,0]).astype(int),2*len(ts))
    axis=np.minimum((P.d*u[:,1]).astype(int),P.d-1)
    x=2*u[:,2:]-1
    for j in range(len(ts)):
        ia=choice==1+j;ib=choice==1+len(ts)+j
        for i in range(P.d):
            x[ia,i]=np.interp(u[ia,i+2],CDF[j,i%types,0],edges)
            ik=ib&(axis==i);il=ib&(axis!=i)
            x[ik,i]=np.interp(u[ik,i+2],CDF[j,i%types,1],edges)
            x[il,i]=np.interp(u[il,i+2],CDF[j,i%types,0],edges)
    bins=np.clip(((x+1)/dx).astype(int),0,len(mid)-1)
    logs=[np.zeros(n)]
    for j in range(len(ts)):
        base=np.zeros(n);ratio=np.empty((P.d,n))
        for i in range(P.d):
            v=np.maximum(2*D[j,i%types,0,bins[:,i]],1e-300);l=np.maximum(2*D[j,i%types,1,bins[:,i]],1e-300)
            base+=np.log(v);ratio[i]=np.log(l)-np.log(v)
        logs.extend([base,base+logsumexp(ratio,axis=0)-np.log(P.d)])
    return x,np.exp(np.log(2*len(ts)+1)-logsumexp(logs,axis=0))

def rms(A,w,wt=None):
    if A.ndim==1:return np.sqrt(np.mean(w*A*A))
    if wt is None:return np.sqrt(np.mean(w[:,None]*A*A,axis=0))
    return np.sqrt(np.sum(w[:,None]*A*A*wt)/len(w))

def defects(V,L,labels,w,kernel):
    """Independent differential evaluation; no substitution of the resolvent identity."""
    errs=[]
    for j,(shift,power) in enumerate(labels,1):
        prev=0 if power==1 else j-1
        rhs=shift*V[:,prev] if kernel=='power' or power==1 else L[:,prev]-shift*V[:,prev]
        r=L[:,j]+shift*V[:,j]-rhs
        errs.append(rms(r,w)/max(rms(rhs,w),1e-300))
    return np.array(errs)

def action_matrix(labels,kernel):
    """Formal normalized resolvent identities. Column zero is handled as Lg."""
    H=np.zeros((len(labels)+1,len(labels)+1))
    for j,(shift,power) in enumerate(labels,1):
        if power==1:
            H[0,j]=shift;H[j,j]=-shift
        elif kernel=='power':
            H[j-1,j]=shift;H[j,j]=-shift
        else:
            H[:,j]=H[:,j-1];H[j-1,j]-=shift;H[j,j]-=shift
    return H

def identity_action(raw,W,C,H):
    # The action on the initial profile is not covered by resolvent identities.
    # For all other columns apply identities in coefficient space.
    HC=np.asarray(H.astype(np.longdouble)@C.astype(np.longdouble),dtype=float)
    return transformed(raw,W,HC)[0]+raw[3]*C[0]

def orth_rank(V,L,w,rtol,cap,graph):
    sw=np.sqrt(w/len(w));A=V*sw[:,None];A=np.vstack([A,graph*L*sw[:,None]]) if graph else A;sc=np.maximum(la.norm(A,axis=0),1e-300)
    _,s,vt=la.svd(A/sc,full_matrices=False);r=min(cap,int(np.sum(s>s[0]*rtol)))
    C=(vt[:r].T/sc[:,None])/s[:r]
    return V@C,L@C,C,s

def sampled_spectrum(V,L,w):
    """Mass-normalized sampled Galerkin operator; diagnostic only (not a proof
    of strong least-squares stability)."""
    sw=np.sqrt(w/len(w));Q,R=la.qr(V*sw[:,None],mode='economic')
    H=la.solve_triangular(R.T,(Q.T@(L*sw[:,None])).T,lower=True).T
    return float(np.min(la.eigvalsh((H+H.T)/2))),float(np.min(la.eigvals(H).real))

def recover(V,L,w,F,t,p,slabs,grading):
    if grading==1:
        return strong(V,L,w,F,t,p,slabs,np.zeros(V.shape[1]))[:2]
    # Same V2 local Legendre residual formulation, only a graded partition.
    cuts=np.linspace(0,1,slabs+1)**grading
    Z=np.empty((V.shape[1],len(t)));DZ=np.empty_like(Z);a=np.zeros(V.shape[1])
    for j in range(slabs):
        left,right=cuts[j:j+2];dt=right-left
        ix=(t>=left)&((t<right) if j<slabs-1 else (t<=right))
        q=np.r_[(t[ix]-left)/dt,1.]
        z,dz,_,_=strong(V,dt*L,w,lambda tt:dt*F(left+dt*tt),q,p,1,a)
        Z[:,ix]=z[:,:-1];DZ[:,ix]=dz[:,:-1]/dt;a=z[:,-1]
    return Z,DZ

def solve(args):
    from benchmarks import sample
    rows=[];outfile=Path(args.output);outfile.parent.mkdir(parents=True,exist_ok=True)
    if outfile.exists():raise FileExistsError(f'Choose a new output path: {outfile}')
    if not all(sig>0 for sig in args.shifts) or args.powers<1 or args.nodes<8 or args.quad<2 or args.grading<=0:raise ValueError('invalid discretization or shifts')
    s,weights=quadrature(args.quad);W,labels=rational_weights(s,weights,args.shifts,args.powers,args.kernel)
    zv,wtime=roots_legendre(args.validation_time);t=np.r_[0,(zv+1)/2,1];wt=np.r_[0,wtime/2,0]
    for d in args.dims:
        P=B6(d);st=time.perf_counter();coefs=factor_coefficients(P,args.nodes,s)
        factor_seconds=time.perf_counter()-st;print('factor construction',d,round(factor_seconds,3),flush=True)
        for seed in args.seeds:
            sampler={"transport":transport_sample,"masked":masked_transport_sample,"hybrid":hybrid_sample,"operator":operator_aware_sample}[args.sampler]
            x,w=sampler(P,args.points,seed);xv,wv=sampler(P,args.validation,seed+9999)
            st=time.perf_counter();raw=raw_values(P,x,coefs);rawv=raw_values(P,xv,coefs);V0,L0=values(raw,W);Vv0,Lv0=values(rawv,W);setup=time.perf_counter()-st
            G=V0[:,0];LG=L0[:,0];Gv=Vv0[:,0];LGv=Lv0[:,0]
            true_norm,lift_norm=P.true_norms(t,wt)
            Y=P.exact_matrix(xv,t);den=rms(Y,wv,wt)
            if args.ref_check:
                Y2=P.exact_matrix(xv,t,nx=2401,nq=64);refdiff=rms(Y-Y2,wv,wt)/den
            else:refdiff=np.nan
            defect=defects(Vv0,Lv0,labels,wv,args.kernel)
            print('d',d,'seed',seed,'sample/true reference norm',den/true_norm,'max resolvent defect',defect.max(),flush=True)
            for cap in args.ranks:
                begin=time.perf_counter();V,L,C,sing=orth_rank(V0,L0,w,args.rtol,cap,args.graph)
                if args.stable:
                    V,L=transformed(raw,W,C);Vv,Lv=transformed(rawv,W,C)
                else:
                    Vv=Vv0@C;Lv=Lv0@C
                # Fit PDE only, zero correction IC as in V2; reference used below.
                F=lambda tt:np.broadcast_to(-LG[:,None],(len(x),len(tt)))
                Lfit=identity_action(raw,W,C,action_matrix(labels,args.kernel)) if args.action=='identity' else L
                trsym,treig=sampled_spectrum(V,Lfit,w);vasym,vaeig=sampled_spectrum(Vv,Lv,wv)
                Z,DZ=recover(V,Lfit,w,F,t,args.pt,args.slabs,args.grading)
                seconds=time.perf_counter()-begin
                pred=Gv[:,None]+Vv@Z
                err=rms(pred-Y,wv,wt)/den
                resid=Vv@DZ+Lv@Z+LGv[:,None]
                rrel=rms(resid,wv,wt)/rms(LGv,wv)
                # Optional best spatial projection, a lower bound on approximation error.
                sw=np.sqrt(wv/len(xv));a=la.lstsq(Vv*sw[:,None],(Y-Gv[:,None])*sw[:,None],cond=1e-12)[0]
                proj=rms(Vv@a-(Y-Gv[:,None]),wv,wt)/den
                row=dict(d=d,seed=seed,sampler=args.sampler,points=args.points,validation=args.validation,nodes=args.nodes,quad=args.quad,powers=args.powers,shifts=';'.join(map(str,args.shifts)),kernel=args.kernel,action=args.action,graph=args.graph,stable=args.stable,rank_cap=cap,rank=V.shape[1],rtol=args.rtol,pt=args.pt,slabs=args.slabs,grading=args.grading,relative_rms=err,true_ref_norm=true_norm,sampled_ref_norm=den,reference_difference=refdiff,lift_only_true=lift_norm/true_norm,projection=proj,validation_residual_relative=rrel,initial_rms=rms(pred[:,0]-Gv,wv),min_train_symmetric_eigenvalue=trsym,min_train_real_eigenvalue=treig,min_validation_symmetric_eigenvalue=vasym,min_validation_real_eigenvalue=vaeig,max_resolvent_defect=defect.max(),median_resolvent_defect=np.median(defect),factor_seconds=factor_seconds,spatial_setup_seconds=setup,solve_seconds=seconds,condition_ratio=sing[0]/sing[V.shape[1]-1])
                rows.append(row);print(row,flush=True)
                with outfile.open('w',newline='') as f:
                    wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dims',nargs='+',type=int,default=[2,8]);p.add_argument('--seeds',nargs='+',type=int,default=[42]);p.add_argument('--points',type=int,default=2048);p.add_argument('--sampler',choices=['transport','masked','hybrid','operator'],default='transport');p.add_argument('--validation',type=int,default=4096);p.add_argument('--validation-time',type=int,default=128);p.add_argument('--nodes',type=int,default=96);p.add_argument('--quad',type=int,default=12);p.add_argument('--powers',type=int,default=8);p.add_argument('--kernel',choices=['power','cayley'],default='power');p.add_argument('--action',choices=['derivative','identity'],default='derivative');p.add_argument('--shifts',nargs='+',type=float,default=[4,16,64]);p.add_argument('--ranks',nargs='+',type=int,default=[8,16,25]);p.add_argument('--rtol',type=float,default=1e-10);p.add_argument('--graph',type=float,default=0.);p.add_argument('--stable',action='store_true');p.add_argument('--pt',type=int,default=8);p.add_argument('--slabs',type=int,default=32);p.add_argument('--grading',type=float,default=1.);p.add_argument('--ref-check',action='store_true');p.add_argument('--output',default='pilot.csv');solve(p.parse_args())
