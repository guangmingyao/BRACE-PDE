"""Original B1--B5 modal audit; no numerical recovery or benchmark changes."""
import argparse,sys
import numpy as np
from scipy.special import roots_legendre
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--v2',required=True);p.add_argument('--output',default='original_audit.csv');a=p.parse_args();sys.path.insert(0,a.v2)
from benchmarks import PDE
from test_b6 import B6
x,w=roots_legendre(96);t,wt=roots_legendre(128);t=(t+1)/2;wt/=2
rows=[]
for d in (2,8,16,32,50,100):
 for case in ('heat','reaction','correlated','nonseparable','nonsmooth'):
    P=PDE(d,case);l=P._lambda[:,None];beta=P._coef[:,None];E=np.exp(-l*t)
    if case in ('heat','reaction'):
        C=beta*E
        if case=='reaction':
            o=P._omega[:,None];C=C+.3*beta*(l*np.sin(o*t)-o*np.cos(o*t)+o*E)/(l*l+o*o)
        # normalized spatial measure; sine modes orthonormal
        lift=np.sqrt(((C-beta)**2).sum(0)@wt/((C*C).sum(0)@wt))
        lo,hi=float(l.min()),float(l.max())
    elif case=='correlated':
        # Exact spatial integrals of g0, g0^2, and <g0,phi_m> via product quadrature.
        def moments(k):
            s=np.sqrt(2)*np.sin(k*np.pi*(x+1)/2);return np.array([np.sum(w*s)/2,np.sum(w*x*x*s)/2])
        mm={k:moments(k) for k in range(1,9)};cross=[]
        for mode in P._modes:
            ks=np.ones(d,dtype=int)
            for i,k in mode:ks[i]=k
            z=np.array([mm[k] for k in ks]);val=np.prod(z[:,0])+sum(z[i,1]*np.prod(np.delete(z[:,0],i)) for i in range(d))/d;cross.append(val)
        C=beta*t*np.exp(np.where(np.arange(len(beta))%2==0,.3,-.4)[:,None]*t);gn=1+2/3+1/9+4/(45*d);corr=(C*C).sum(0);full=gn*np.exp(-2*t)+2*np.exp(-t)*(np.array(cross)@C)+corr
        lift=np.sqrt(corr@wt/(full@wt));lo=hi=np.nan
    else:lift=1.;lo=hi=np.nan
    rows.append(dict(d=d,case=case,lift_only_relative=lift,lambda_min=lo,lambda_max=hi))
pd.DataFrame(rows).to_csv(a.output,index=False);print(pd.DataFrame(rows).pivot(index='d',columns='case',values='lift_only_relative').to_string())
