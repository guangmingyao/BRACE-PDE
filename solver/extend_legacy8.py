"""Fill B6--B8 legacy SI--OA controls, frozen 8D primary protocol.
B6 uses unchanged V2 routines. B7/B8 generalize only the operator and data
providers: same source SVD, trace kernel, FD stencil, OA rank and shifts.
No reference data are evaluated before recovering the coefficients.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import argparse,csv,json,time,hashlib
from pathlib import Path
import numpy as np
from scipy import linalg as la
from scipy.interpolate import BarycentricInterpolator
from combined_space import source_space,operator_space,join_spaces,Space,SNAPSHOTS,SHIFTS
from run import orth,compress,pool
from legacy_core import traces
from run_combined import strong
from framework import rms,time_grid,faces
from b6_reference import B6,transport_sample
import b7_solver as r7
from b8_data import Data,prepare,Q,K
from direct_actions import focused_sample
from backends import mode_list
from benchmarks import spatial_modes

def b8_sine(P,x):
    d=P.d;M=np.kron(np.eye(d//2),Q)/2;k=np.resize(K,d);m=mode_list(d,7)
    V,L=spatial_modes(x,m,M,np.zeros(d),-k.sum())
    for j,mode in enumerate(m):
        kk=np.ones(d)
        for i,h in mode:kk[i]=h
        th=np.pi/2*(x+1)*kk;z=np.sqrt(2)*np.sin(th);dz=np.sqrt(2)*np.cos(th)*np.pi/2*kk
        p=np.ones(len(x));g=p*0
        for i in range(d):g=g*z[:,i]-p*k[i]*x[:,i]*dz[:,i];p*=z[:,i]
        L[:,j]+=g
    return V,L

def extended_source(P,x,w,xv,seed,F,terms,fd_step=.001):
    """Unchanged SI construction, generalized differential action.
    terms(y) returns weighted second and first directional derivatives and c.
    """
    S=F(x);sw=np.sqrt(w/len(w));sc=np.maximum(la.norm(S*sw[:,None],axis=0),1e-30)
    _,s,vt=la.svd(S*sw[:,None]/sc,full_matrices=False)
    if s[0]<1e-13:return None,'zero source snapshot span',0,0
    keep=s>s[0]*1e-10;C=(vt[keep].T/sc[:,None])/s[keep];raw=C.shape[1]
    b,_=traces(P.d,'sobol',seed+715,16,0);T=F(b[:,1:])@C
    _,s,v=la.svd(T,full_matrices=True);rk=int(np.sum(s>max(1e-8,s[0]*1e-9))) if len(s) else 0
    C=C@v[rk:].T
    if C.shape[1]==0:return None,'empty sampled trace nullspace',raw,rk
    def val(y):return F(y)@C
    def op(y):
        V=val(y);dd,df,c=terms(y);L=np.asarray(c)*V
        def diff(v,second):
            active=np.abs(v)>1e-14;u=v[active];z=y[:,active]
            pos=np.min(np.where(u>0,(1-z)/abs(u),(1+z)/abs(u)),axis=1)
            neg=np.min(np.where(u>0,(1+z)/abs(u),(1-z)/abs(u)),axis=1)
            out=np.empty_like(V);m=np.minimum(pos,neg)>fd_step*1.01
            if m.any():
                out[m]=(val(y[m]+fd_step*v)-2*V[m]+val(y[m]-fd_step*v))/fd_step**2 if second else (val(y[m]+fd_step*v)-val(y[m]-fd_step*v))/(2*fd_step)
            for sign in [-1,1]:
                k=~m&((pos>=neg) if sign==1 else (neg>pos))
                if k.any():
                    h=np.minimum(fd_step,.3*(pos if sign==1 else neg)[k]);step=sign*h[:,None]*v
                    v1=val(y[k]+step);v2=val(y[k]+2*step)
                    out[k]=(2*V[k]-5*v1+4*v2-val(y[k]+3*step))/h[:,None]**2 if second else sign*(-3*V[k]+4*v1-v2)/(2*h[:,None])
            return out
        for a,v in dd:L+=np.asarray(a).reshape(-1,1)*diff(v,True)
        for a,v in df:L+=np.asarray(a).reshape(-1,1)*diff(v,False)
        return V,L
    V,L=op(x);q=val(xv);bt,_=traces(P.d,'sobol',seed+812,16,0);Vb=val(bt[:,1:])
    V,L,C=orth(V,L,w)
    return Space(V,L,q@C,Vb@C),'sampled trace nullspace',raw,rk

def extended_oa(P,x,w,xv,seed,Ffun,eval_bank):
    V0,L0=eval_bank(x);Vv0,_=eval_bank(xv);V,L,C=orth(V0,L0,w);Vv=Vv0@C
    if V.shape[1]>len(x)//2:raise ValueError('insufficient auxiliary spatial sampling')
    bb,_=traces(P.d,'sobol',seed+812,16,0);Vb=eval_bank(bb[:,1:])[0]@C
    S=Ffun(SNAPSHOTS);sw=np.sqrt(w/len(w));B=la.lstsq(V*sw[:,None],S*sw[:,None],cond=1e-11)[0]
    if la.norm(B)<1e-13:raise ValueError('zero source snapshot span')
    _,s,U=la.svd(S*sw[:,None],full_matrices=False);keep=s>s[0]*1e-9;S=S@U[keep].T;blocks=[B]
    for shift in SHIFTS:blocks.append(la.lstsq((L+shift*V)*sw[:,None],S*sw[:,None],cond=1e-11)[0])
    C=compress(V,np.column_stack(blocks),w,12)
    return Space(V@C,L@C,Vv@C,Vb@C)

PROTOCOL={6:(8192,8192),7:(4096,4096),8:(4096,8192)}
def run(b,seed):
    d=8;n,nv=PROTOCOL[b];t,wt=time_grid(96);start=time.perf_counter()
    if b==6:
        P=B6(d);x,w=transport_sample(P,n,seed);xv,wv=transport_sample(P,nv,seed+9999)
        Gv,_=P.lift_matrix(xv,t);Ffun=lambda tt:-P.lift_matrix(x,tt)[1];reference=lambda:P.exact_matrix(xv,t,nx=2401,nq=64)
        S,_,info=source_space(P,x,w,xv,seed,fd_step=.001);raw=rk=None
        O,_,_=operator_space(P,x,w,xv,seed,7,12,Ffun,P.initial_x(x))
        sampler='transport_sample'
    elif b==7:
        P=r7.B7(d);x,w=r7.tilted_sample(d,n,seed);xv,wv=r7.tilted_sample(d,nv,seed+9999)
        Ffun=P.forcing_provider(x);F=lambda y:P.forcing_provider(y)(SNAPSHOTS)
        Gv=np.zeros((nv,len(t)));reference=lambda:P.reference(xv,t)
        def terms(y):
            a,ap=P.coefficients(y);return [(-a,v) for v in np.eye(d)]+[(-.3,P.v)],[(-ap,P.v)],0.
        S,info,raw,rk=extended_source(P,x,w,xv,seed,F,terms)
        O=extended_oa(P,x,w,xv,seed,Ffun,r7.SineDictionary(P,7).eval)
        sampler='tilted_sample'
    else:
        P=Data(d);x,w=focused_sample(P,n,seed);xv,wv=focused_sample(P,nv,seed+9999)
        dr,_=prepare(P,x);dv,rv=prepare(P,xv);Gv,_=dv(t);_,F0=dr(SNAPSHOTS)
        # Identical interpolation of prescribed forcing used by the frozen B8 backend.
        Ffun=BarycentricInterpolator(SNAPSHOTS,F0,axis=1);reference=lambda:rv(t)
        def F(y):return prepare(P,y)[0](SNAPSHOTS)[1]
        k=np.resize(K,d);e,U=la.eigh(np.kron(np.eye(d//2),Q)/2)
        def terms(y):return [(-a,v) for a,v in zip(e,U.T)],[(-k[i]*y[:,i],v) for i,v in enumerate(np.eye(d))],-k.sum()
        S,info,raw,rk=extended_source(P,x,w,xv,seed,F,terms)
        O=extended_oa(P,x,w,xv,seed,Ffun,lambda y:b8_sine(P,y))
        sampler='focused_sample'
    H,ns,no,_=join_spaces(S,O,w);V,L,Vv,Vb=H.arrays()
    print(f'B{b} seed={seed} SI={ns} OA={no} source={info}; recovering',flush=True)
    setup=time.perf_counter()-start
    Z,DZ,_,_=strong(V,L,w,Ffun,t,8,32,np.zeros(H.rank))
    recovery=time.perf_counter()-start-setup;Y=reference();R=Y-Gv;err=rms(Vv@Z-R,wv,wt)
    den=rms(Y,wv,wt);cor=rms(R,wv,wt);rel=err/den
    return dict(benchmark=f'B{b}',d=d,seed=seed,method='legacy-union',recovery='strong',rank=H.rank,rank_oa_cap=12,source_rank=ns,operator_rank=O.rank,retained_si=ns,retained_oa=no,raw_source_rank=raw,trace_rank=rk,source_info=info,relative_rms=rel,correction_relative=err/cor,points=n,validation=nv,validation_time=96,pt=8,slabs=32,degree=7,fd_step=.001,sampler=sampler,setup_seconds=setup,recovery_seconds=recovery,total_seconds=time.perf_counter()-start,boundary_sample_max=float(np.max(np.abs(Vb@Z))),status='ok' if np.isfinite(rel) and rel<1e6 else 'numerical_failure',backend='V2 SI+OA extended with benchmark data and full operator')
def main():
    p=argparse.ArgumentParser();p.add_argument('--benchmarks',nargs='+',type=int,choices=[6,7,8],default=[6,7,8]);p.add_argument('--seeds',nargs='+',type=int,default=[314,414,514]);p.add_argument('--output',default='results/legacy_extension8');a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    plan=dict(benchmarks=a.benchmarks,seeds=a.seeds,protocol=PROTOCOL,degree=7,rank_oa=12,fd_step=.001,pt=8,slabs=32,validation_time=96,shifts=SHIFTS.tolist(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    rows=[]
    for b in a.benchmarks:
        for seed in a.seeds:
            try:r=run(b,seed)
            except Exception as e:
                import traceback;traceback.print_exc()
                r=dict(benchmark=f'B{b}',d=8,seed=seed,method='legacy-union',recovery='strong',status='failed',detail=repr(e))
            rows.append(r);print(r,flush=True)
            with (out/'all_records.csv').open('w',newline='') as f:
                wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));wr.writeheader();wr.writerows(rows)
if __name__=='__main__': main()
