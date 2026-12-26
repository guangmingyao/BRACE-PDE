"""Absorbing-box B6 pilot; unchanged V2 spatial construction and residual solver."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,sys,time
import numpy as np
from scipy.special import roots_legendre
class B6:
    def __init__(self,d):
        self.d=d;self.case='advection_absorbing';self.A=.02*np.eye(d);self.b=np.resize([.6,.4],d);self.c=0.;self.m=np.resize([-.45,-.30],d);self.s=.2;self.k=.02;self.beta=self.b/(2*self.k)
        z,w=roots_legendre(512);q,_,_=self.factors(z[:,None]);self.norm=np.sqrt((w[:,None]*q*q).sum(0)/2)
    def factors(self,x):
        r=(x-self.m)/self.s**2;e=np.exp(-.5*((x-self.m)/self.s)**2);g=1-x*x
        return g*e,(-2*x-g*r)*e,(-2+4*x*r+g*(r*r-1/self.s**2))*e
    def initial_x(self,x):return np.prod(self.factors(x)[0]/self.norm,axis=1)
    def lift_matrix(self,x,t):
        q,qp,qpp=(a/self.norm for a in self.factors(x));v=np.prod(q,axis=1);l=np.zeros(len(x))
        for i in range(self.d):l+=(-self.k*qpp[:,i]+self.b[i]*qp[:,i])*np.prod(np.delete(q,i,axis=1),axis=1)
        return np.repeat(v[:,None],len(t),1),np.repeat(l[:,None],len(t),1)
    def forcing_matrix(self,x,t):return np.zeros((len(x),len(t)))
    def reference_splines(self,t,nx=1201,nq=48):
        from scipy.interpolate import CubicSpline
        grid=np.linspace(-1,1,nx);nodes,weights=roots_legendre(nq);out={}
        for i in range(min(2,self.d)):
            vals=np.empty((nx,len(t))); b=self.b[i];m=self.m[i];norm=self.norm[i];k=self.k
            for j,tj in enumerate(t):
                if tj==0:vals[:,j]=(1-grid**2)*np.exp(-.5*((grid-m)/self.s)**2)/norm;continue
                sd=np.sqrt(2*k*tj);center=grid-b*tj;lo=np.maximum(-1,center-12*sd);hi=np.minimum(1,center+12*sd);half=np.maximum(0,(hi-lo)/2);y=(hi+lo)[:,None]/2+half[:,None]*nodes
                x=grid[:,None];dist=x-y;ratio=np.zeros_like(y)
                # Divide each Dirichlet image by the direct heat kernel before applying drift.
                for ell in range(-2,3):
                    ratio+=np.exp(np.minimum(0,-((dist+4*ell)**2-dist**2)/(4*k*tj)))-np.exp(np.minimum(0,-((x+y+2+4*ell)**2-dist**2)/(4*k*tj)))
                q=(1-y*y)*np.exp(-.5*((y-m)/self.s)**2)/norm
                vals[:,j]=half*((np.exp(-.5*((y-center[:,None])/sd)**2)/(np.sqrt(2*np.pi)*sd)*ratio*q)@weights)
                vals[[0,-1],j]=0
            out[i]=CubicSpline(grid,vals,axis=0)
        return out
    def exact_matrix(self,x,t,nx=1201,nq=48):
        spl=self.reference_splines(t,nx,nq);Y=np.ones((len(x),len(t)))
        for i in range(self.d):Y*=spl[i%2](x[:,i])
        Y[:,t==0]=self.initial_x(x)[:,None];return Y
    def true_norms(self,t,wt):
        x,w=roots_legendre(256);norms=np.ones(len(t));cross=np.ones(len(t));spl=self.reference_splines(t)
        for i in range(self.d):
            z=spl[i%2](x);q=self.factors(x[:,None])[0][:,i]/self.norm[i];norms*=np.sum(w[:,None]*z*z/2,axis=0);cross*=np.sum(w[:,None]*z*q[:,None]/2,axis=0)
        return np.sqrt(norms@wt),np.sqrt((norms+1-2*cross)@wt)

def transport_sample(P,n,seed):
    """Mixture of uniform and five truncated product Gaussians based on IC and drift.
    Importance weights target normalized Lebesgue measure. No exact PDE values.
    """
    from scipy.special import ndtr,ndtri,logsumexp
    from scipy.stats import qmc
    u=qmc.Sobol(P.d+1,scramble=True,seed=seed).random_base2(int(np.ceil(np.log2(n))))[:n]
    centers=np.array([P.m+t*P.b for t in np.linspace(0,1,5)])
    sig=np.sqrt((P.s**2+2*P.k*np.linspace(0,1,5))/2)
    lo=ndtr((-1-centers)/sig[:,None]);hi=ndtr((1-centers)/sig[:,None]);width=hi-lo
    choice=np.minimum((6*u[:,0]).astype(int),5);x=2*u[:,1:]-1
    for j in range(5):
        ids=choice==j+1;x[ids]=centers[j]+sig[j]*ndtri(lo[j]+width[j]*u[ids,1:])
    logrel=[np.zeros(n)]
    for j in range(5):
        z=(x-centers[j])/sig[j];logrel.append(np.sum(np.log(2/(np.sqrt(2*np.pi)*sig[j]*width[j]))-.5*z*z,axis=1))
    return x,np.exp(np.log(6)-logsumexp(np.array(logrel),axis=0))

def main():
    p=argparse.ArgumentParser();p.add_argument('--v2',required=True);p.add_argument('--dims',nargs='+',type=int,default=[2,8]);p.add_argument('--degrees',nargs='+',type=int,default=[7]);p.add_argument('--configs',nargs='+',default=['B','D']);p.add_argument('--points',type=int,default=2048);p.add_argument('--validation',type=int,default=4096);p.add_argument('--seed',type=int,default=42);p.add_argument('--rank',type=int,default=12);p.add_argument('--pt',type=int,default=8);p.add_argument('--slabs',type=int,default=32);p.add_argument('--sampler',choices=['original','transport'],default='original');p.add_argument('--output',default='b6_pilot.csv');args=p.parse_args();sys.path.insert(0,args.v2)
    from run_combined import strong,pool,orth
    from combined_space import source_space,operator_space,join_spaces
    from benchmarks import sample
    import pandas as pd
    tv,tw=roots_legendre(128);t=np.r_[0,(tv+1)/2,1];wt=np.r_[0,tw/2,0];rows=[]
    for d in args.dims:
        P=B6(d);P2=P;sampler=(lambda n,s: transport_sample(P,n,s)) if args.sampler=='transport' else (lambda n,s:sample(d,n,s));x,w=sampler(args.points,args.seed);xv,wv=sampler(args.validation,args.seed+9999);Gv,_=P.lift_matrix(xv,t);Y=P.exact_matrix(xv,t);Y2=P2.exact_matrix(xv,t,nx=2401,nq=64);F=lambda tt:-P.lift_matrix(x,tt)[1];u0=P.initial_x(x)
        rms=lambda z:np.sqrt(np.sum(wv[:,None]*z*z*wt)/len(xv));den=rms(Y);ref,corr=P.true_norms(t,wt);refdiff=rms(Y-Y2)/den
        assert refdiff<1e-6,refdiff
        print('d',d,'refnorm',ref,'sample norm',den,'reference diff',refdiff,'lift error',corr/ref,flush=True)
        for ps in args.degrees:
            for cfg in args.configs:
                st=time.perf_counter();row=dict(sampler=args.sampler,d=d,degree=ps,config=cfg,seed=args.seed,N=args.points,Nval=args.validation,pt=args.pt,slabs=args.slabs,fd_step=.001,ref_norm=ref,validation_norm=den,reference_difference=refdiff,lift_only_true=corr/ref,lift_only_sample=rms(Y-Gv)/den)
                try:
                    if cfg=='B':
                        V0,L0=pool(P,x,ps,'sine');V,L,C=orth(V0,L0,w);Vv=pool(P,xv,ps,'sine')[0]@C;si=oa=0
                    else:
                        S,_,_=source_space(P,x,w,xv,args.seed,fd_step=.001);O,_,_=operator_space(P,x,w,xv,args.seed,ps,args.rank,F,u0);H,si,oa,_=join_spaces(S,O,w);V,L,Vv,_=H.arrays()
                    if V.shape[1]>len(x)//2:raise ValueError('insufficient sampling')
                    setup=time.perf_counter()-st;sw=np.sqrt(wv[:,None]/len(xv));proj=np.linalg.lstsq(sw*Vv,sw*(Y-Gv),rcond=1e-11)[0];row['best_sampled_projection_error']=rms(Vv@proj-(Y-Gv))/den;Z,DZ,_,_=strong(V,L,w,F,t,args.pt,args.slabs,np.zeros(V.shape[1]));err=rms(Gv+Vv@Z-Y);row.update(status='ok',rank=V.shape[1],si=si,oa=oa,error=err/den,correction_error=err/rms(Y-Gv),setup_seconds=setup,seconds=time.perf_counter()-st)
                except Exception as e:row.update(status='failed',detail=repr(e))
                rows.append(row);print(row,flush=True);pd.DataFrame(rows).to_csv(args.output,index=False)
if __name__=='__main__':main()
