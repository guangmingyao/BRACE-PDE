from test_b6 import B6
from scipy.special import roots_legendre
import pandas as pd
import numpy as np
x,w=roots_legendre(256); t,wt=roots_legendre(160);t=(t+1)/2;wt/=2
P=B6(2); spl=P.reference_splines(t,nx=1601,nq=64); n=[];c=[]
for i in range(2):
 z=spl[i](x);q=P.factors(x[:,None])[0][:,i]/P.norm[i];n.append((w[:,None]*z*z/2).sum(0));c.append((w[:,None]*z*q[:,None]/2).sum(0))
rows=[]
for d in [2,8,16,32,50,100]:
 a=(d+1)//2;b=d//2;norm=n[0]**a*n[1]**b;cross=c[0]**a*c[1]**b;mu=.02*np.pi**2*d/4;ex=-np.expm1(-mu)/mu;ex2=-np.expm1(-2*mu)/(2*mu);rows.append(dict(d=d,reference_norm=np.sqrt(norm@wt),lift_only_error=np.sqrt((norm+1-2*cross)@wt/(norm@wt)),lower_bound=np.sqrt((1-2*ex+ex2)/ex2)))
pd.DataFrame(rows).to_csv('b6_lift_audit_reproduced.csv',index=False)
