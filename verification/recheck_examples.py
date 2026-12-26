"""Independent implementation of Examples 1--2, using the published equations.
Historical CSVs are preserved; original historical sampling/PHS scripts were not retrieved.
This rerun checks theory and the two low-dimensional polynomial trial fits.
"""
from pathlib import Path
from itertools import combinations,product
import numpy as np
from numpy.polynomial import Polynomial as P
from numpy.polynomial.legendre import leggauss
import csv
from scipy.linalg import lstsq
out=Path(__file__).resolve().parent/'recheck';out.mkdir(exist_ok=True)
def save(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def interp(t,x,S,h):
    result=np.zeros(len(x))
    for signs in product([-1,1],repeat=len(S)):
        y=x.copy();w=np.ones(len(x))
        for i,sign in zip(S,signs):
            y[:,i]=sign;w*= (1+sign*x[:,i])/2
        result+=w*h(t,y)
    return result
rows=[]
for d in [2,4,6,8]:
    rng=np.random.default_rng(20261120+d)
    n=1024*d;t=rng.random(n);x=rng.uniform(-1,1,(n,d));x[np.arange(n),rng.integers(d,size=n)]=rng.choice([-1,1],n)
    pairs=[(i,i+d//2) for i in range(d//2)]
    h=lambda t,x:t*sum(x[:,i]**2*x[:,j]**2 for i,j in pairs)
    pair=sum(interp(t,x,[i],h)+interp(t,x,[j],h)-interp(t,x,[i,j],h) for i,j in pairs)/len(pairs)
    exact=sum((-1)**(k+1)*interp(t,x,S,h) for k in range(1,d+1) for S in combinations(range(d),k))
    ep=np.max(abs(h(t,x)-pair));ee=np.max(abs(h(t,x)-exact));bound=1-2/d
    assert ep<=bound+1e-12 and ee<1e-11
    rows.append(dict(d=d,N=n,pair_error=ep,exact_error=ee,bound=bound,pair_queries=4*d,exact_queries=3**d-1))
save('lift_recheck.csv',rows)
def grid(n):
    z,w=leggauss(n);t,x,y=np.meshgrid((z+1)/2,z,z,indexing='ij');wt=np.einsum('i,j,k->ijk',w/2,w/2,w/2)
    return t.ravel(),x.ravel(),y.ravel(),wt.ravel()
def basis(t,x,y,pt,ps,kind):
    vs=[];rs=[];xs=[];ys=[]
    for k in range(pt+1):
      for i in range(ps+1):
       for j in range(ps-i+1):
        T=P([0]*(k+1)+[1]);X=P([0]*i+[1])*P([1,0,-1]);Y=P([0]*j+[1])*P([1,0,-1])
        z=T(t)*X(x)*Y(y);vs.append(z)
        rs.append(T.deriv()(t)*X(x)*Y(y)-T(t)*(X.deriv(2)(x)*Y(y)+X(x)*Y.deriv(2)(y))+z)
        xs.append(T(t)*X.deriv()(x)*Y(y));ys.append(T(t)*X(x)*Y.deriv()(y))
    return tuple(np.column_stack(v) for v in [vs,rs,xs,ys])
def ref(t,x,y,kind):
    chi=(1-x*x)*(1-y*y)
    if kind=='polynomial':
        T=t*(1-t);Dt=1-2*t;X=1-x*x;Y=1-y*y;Dx=-2*x;Dy=-2*y;Dxx=Dyy=-2
    else:
        k=np.pi/2;T=t*np.exp(.3*t);Dt=(1+.3*t)*np.exp(.3*t)
        X=(1-x*x)*np.sin(k*x);Y=(1-y*y)*np.cos(k*y)
        Dx=-2*x*np.sin(k*x)+(1-x*x)*k*np.cos(k*x)
        Dy=-2*y*np.cos(k*y)-(1-y*y)*k*np.sin(k*y)
        Dxx=-2*np.sin(k*x)-4*x*k*np.cos(k*x)-k*k*X
        Dyy=-2*np.cos(k*y)+4*y*k*np.sin(k*y)-k*k*Y
    v=T*X*Y
    return v,Dt*X*Y-T*(Dxx*Y+X*Dyy)+v,T*Dx*Y,T*X*Dy
rows=[]
t,x,y,w=grid(12);tv,xv,yv,wv=grid(32)
z,w2=leggauss(32);xx,yy=np.meshgrid(z,z,indexing='ij');ww=np.outer(w2,w2).ravel()/4
for kind in ['polynomial','smooth']:
 for pt,ps in [(0,0),(1,0),(2,3),(3,3),(2,5),(2,7)]:
    _,A,_,_=basis(t,x,y,pt,ps,kind);F=ref(t,x,y,kind)[1]
    c,_,rank,_=lstsq(A*np.sqrt(w)[:,None],F*np.sqrt(w),cond=1e-12)
    V,R,X,Y=basis(tv,xv,yv,pt,ps,kind);u,r,dx,dy=ref(tv,xv,yv,kind)
    rnorm=np.sqrt(wv@((R@c-r)**2));gnorm2=wv@((X@c-dx)**2+(Y@c-dy)**2)
    sup=0
    for tt in np.linspace(0,1,201):
        ts=np.full(xx.size,tt);vv=basis(ts,xx.ravel(),yy.ravel(),pt,ps,kind)[0]
        sup=max(sup,ww@((vv@c-ref(ts,xx.ravel(),yy.ravel(),kind)[0])**2))
    energy=np.sqrt(sup+gnorm2);bound=np.sqrt(2)*np.exp(.5)*rnorm
    assert energy<=bound+1e-11
    if kind=='polynomial' and pt>=1:assert rnorm<1e-9
    rows.append(dict(test=kind,pt=pt,ps=ps,M=len(c),rank=rank,residual=rnorm,energy=energy,bound=bound))
    print(kind,pt,ps,energy,flush=True)
save('energy_recheck.csv',rows)
