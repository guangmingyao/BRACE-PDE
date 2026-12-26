"""B6--B8 proposed reference data; NOT a PDE solver or a v2 modification.
Run python reference_profiles.py to generate 2D profiles and verification CSV.
Requires numpy, scipy, matplotlib. Exact interior values are for validation only.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.linalg import block_diag
ROOT=Path(__file__).resolve().parent


def b6_parameters(d, narrow=False):
    b=np.resize([1.1,.7],d).astype(float)
    b*=np.linalg.norm([1.1,.7])/np.linalg.norm(b)
    return .015, (.15 if narrow else .45), -.5*b, b


def b6(t,x,narrow=False):
    k,s,m,b=b6_parameters(x.shape[-1],narrow)
    r=x-m-t*b; S=s*s+2*k*t
    return np.exp(.5*x.shape[-1]*np.log(s*s/S)-np.sum(r*r,axis=-1)/(2*S))


def b7_parts(t,x):
    d=x.shape[-1]; v=np.ones(d)/np.sqrt(d); z=x@v; s=z-.5*t
    a=1+.4*np.cos(np.pi*z); ap=-.4*np.pi*np.sin(np.pi*z)
    eta=12.; R=np.exp(-eta*s*s); h=-np.expm1(-t)
    # Stable polynomial product derivatives: no division by vanishing factors.
    fac=np.sqrt(15/8)*(1-x*x); fp=-2*np.sqrt(15/8)*x; fpp=-2*np.sqrt(15/8)
    M=np.prod(fac,axis=-1); grad=np.empty_like(x); lap=np.zeros_like(M); vv=np.zeros_like(M)
    for i in range(d):
        rem=np.prod(np.delete(fac,i,axis=-1),axis=-1)
        grad[...,i]=fp[...,i]*rem
        term=fpp*rem;lap+=term;vv+=v[i]**2*term
        for j in range(i):
            vv+=2*v[i]*v[j]*fp[...,i]*fp[...,j]*np.prod(np.delete(fac,[i,j],axis=-1),axis=-1)
    dv=grad@v; q=-2*eta*s; q2=4*eta**2*s*s-2*eta
    u=h*M*R; ut=R*M*(np.exp(-t)+h*eta*s) # 2 eta mu s, mu=.5
    Lu=-h*R*(a*(lap+2*q*dv+q2*M)+.3*(vv+2*q*dv+q2*M)+ap*(dv+q*M))
    return u,ut+Lu,a


def b7(t,x):return b7_parts(t,x)[0]


def b8_parameters(d):
    k=np.resize([1.4,.7],d); m=np.resize([.65,-.5],d).astype(float)
    m*=np.linalg.norm([.65,-.5])/np.linalg.norm(m)
    S=block_diag(*([np.array([[.12,.04],[.04,.18]])]*(d//2)+([np.array([[.12]])] if d%2 else [])))
    Q=block_diag(*([np.array([[.224,.04],[.04,.196]])]*(d//2)+([np.array([[.224]])] if d%2 else [])))
    return k,m,S,Q


def b8_state(t,d):
    k,m,S,Q=b8_parameters(d); rate=k[:,None]+k[None,:]; E=np.exp(-rate*t)
    return m*np.exp(-k*t), S*E+Q*(-np.expm1(-rate*t))/rate


def b8(t,x):
    d=x.shape[-1]; m,S=b8_state(t,d); r=x-m
    sign,ld=np.linalg.slogdet(S); assert sign>0
    return np.exp(-.5*(d*np.log(2*np.pi)+ld+np.einsum('...i,ij,...j->...',r,np.linalg.inv(S),r)))


def boolean_extension(g,t,x):
    """Exact data-only inclusion-exclusion lift for small d; exponential cost."""
    import itertools
    d=x.shape[-1]; out=np.zeros(x.shape[:-1])
    for states in itertools.product((-1,0,1), repeat=d):
        ids=[i for i,s in enumerate(states) if s]
        if not ids: continue
        y=x.copy(); w=np.ones_like(out)*(-1)**(len(ids)+1)
        for i in ids:
            s=states[i]; w*=.5*(1+s*x[...,i]);y[...,i]=s
        out+=w*g(t,y)
    return out


def block_extension(g,t,x,blocks):
    """Data-only factored Boolean lift for strictly positive block-product traces.
    Uses other-block face anchors to obtain each normalized factor, not exact interior.
    Reference demonstration; derivatives and large-d log stabilization still needed.
    """
    d=x.shape[-1]
    if len(blocks)==1:return boolean_extension(g,t,x)
    q=[]; e=[]
    for block in blocks:
        outside=next(i for i in range(d) if i not in block)
        anchor=np.zeros((1,d));anchor[0,outside]=1
        denom=g(t,anchor)[0]
        def factor(t,y):
            X=np.zeros(y.shape[:-1]+(d,));X[...,outside]=1;X[...,block]=y
            return g(t,X)/denom
        y=x[...,block];q.append(factor(t,y));e.append(boolean_extension(factor,t,y))
    anchor=np.zeros((1,d));anchor[0,blocks[0][0]]=1
    # recover C = g(anchor) / q_first(anchor_first); other normalized blocks equal 1
    outside=next(i for i in range(d) if i not in blocks[0]); a2=anchor.copy();a2[0,outside]=1
    ref=np.zeros((1,d));ref[0,outside]=1
    C=g(t,anchor)[0]/(g(t,a2)[0]/g(t,ref)[0])
    # telescoping difference of two products
    out=np.zeros(x.shape[:-1]); prefix=np.ones_like(out)
    for j in range(len(blocks)):
        suffix=np.prod(q[j+1:],axis=0) if j+1<len(q) else 1.
        out+=prefix*e[j]*suffix;prefix*=q[j]-e[j]
    return C*out


def checked_trace(f):
    def g(t,x):
        if not np.all(np.any(np.abs(x)==1,axis=-1) & np.all(np.abs(x)<=1,axis=-1)):
            raise ValueError('Boundary provider received interior points')
        return f(t,x)
    return g


def verify():
    rng=np.random.default_rng(42); rows=[]; h=2e-4; ht=1e-5
    for d in (2,3,8):
        x=rng.uniform(-.65,.65,(32,d));t=.31
        for name,fun in [('B6',b6),('B7',b7),('B8',b8)]:
            u=fun(t,x);ut=(fun(t+ht,x)-fun(t-ht,x))/(2*ht);grad=np.zeros_like(x);H=np.zeros((len(x),d,d))
            for i in range(d):
                ei=np.eye(d)[i]*h;up=fun(t,x+ei);um=fun(t,x-ei)
                grad[:,i]=(up-um)/(2*h);H[:,i,i]=(up-2*u+um)/h**2
                for j in range(i):
                    ej=np.eye(d)[j]*h
                    H[:,i,j]=H[:,j,i]=(fun(t,x+ei+ej)-fun(t,x+ei-ej)-fun(t,x-ei+ej)+fun(t,x-ei-ej))/(4*h*h)
            if name=='B6':
                k,s,m,b=b6_parameters(d);L=-k*np.trace(H,axis1=1,axis2=2)+grad@b;f=0;blocks=[[i] for i in range(d)]
            elif name=='B7':
                v=np.ones(d)/np.sqrt(d);a=1+.4*np.cos(np.pi*(x@v));ap=-.4*np.pi*np.sin(np.pi*(x@v));L=-a*np.trace(H,axis1=1,axis2=2)-.3*np.einsum('i,nij,j->n',v,H,v)-ap*(grad@v);f=b7_parts(t,x)[1]
            else:
                k,m,S,Q=b8_parameters(d);L=-.5*np.einsum('ij,nij->n',Q,H)-np.sum(grad*x*k,axis=1)-sum(k)*u;f=0;blocks=[list(range(i,min(i+2,d))) for i in range(0,d,2)]
            rms=lambda z:float(np.sqrt(np.mean(z*z)))
            residual=rms(ut+L-f)/max(rms(ut)+rms(L)+rms(f),1e-30)
            face_list=[]
            for i in range(d):
                for sign in (-1,1):
                    face=x.copy();face[:,i]=sign;face_list.append(face)
            faces=np.concatenate(face_list,axis=0)
            if name=='B7':trace=float(np.max(np.abs(fun(t,faces))));initial=float(np.max(np.abs(fun(0,x))));match=0.
            else:
                g=checked_trace(fun)
                E=lambda s,y:block_extension(g,s,y,blocks)
                G=lambda s,y:E(s,y)+np.exp(-s)*(fun(0,y)-E(0,y))
                trace=float(np.max(np.abs(G(t,faces)-g(t,faces)))/max(np.max(np.abs(g(t,faces))),1e-30))
                initial=float(np.max(np.abs(G(0,x)-fun(0,x)))/max(np.max(np.abs(fun(0,x))),1e-30))
                match=rms(E(t,x)-boolean_extension(g,t,x))/max(rms(E(t,x)),1e-30) if d<=3 else np.nan
            rows.append(dict(benchmark=name,d=d,relative_fd_pde_defect=residual,initial_defect=initial,boundary_defect=trace,relative_factored_vs_direct_lift=match))
            assert residual<2e-5 and trace<1e-10 and initial<1e-10,rows[-1]
    with (ROOT/'reference_checks.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print('Reference and lift consistency checks passed:',len(rows))


def plots():
    folder=ROOT/'figures';folder.mkdir(exist_ok=True)
    grid=np.linspace(-1,1,111);X,Y=np.meshgrid(grid,grid);P=np.stack([X,Y],axis=-1)
    plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':10,'figure.dpi':140})
    for name,fn,times in [('B6_advection',b6,[0,.5,1]),('B7_heterogeneous',b7,[0,.5,1]),('B8_fokker_planck',b8,[0,.5,1])]:
        values=[fn(t,P) for t in times];vmax=max(v.max() for v in values)
        fig,axes=plt.subplots(1,3,figsize=(9.4,3.3),layout='constrained')
        for ax,t,U in zip(axes,times,values):
            im=ax.pcolormesh(X,Y,U,shading='auto',vmin=0,vmax=vmax,cmap='viridis');ax.set_aspect('equal');ax.set_title(f'$t={t:g}$');ax.set_xlabel('$x_1$');ax.set_ylabel('$x_2$');ax.set_xticks([-1,0,1]);ax.set_yticks([-1,0,1])
        fig.colorbar(im,ax=axes,shrink=.72,label='Reference value')
        fig.savefig(folder/(name+'.pdf'));fig.savefig(folder/(name+'.png'),dpi=220);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(6.8,3.4),layout='constrained')
    U,F,A=b7_parts(.5,P)
    for a,V,title,cmap in [(ax[0],A,'Scalar diffusivity $a(x)$','viridis'),(ax[1],F,'Forcing $f(0.5,x)$','coolwarm')]:
        im=a.pcolormesh(X,Y,V,shading='auto',cmap=cmap);a.set_title(title);a.set_xlabel('$x_1$');a.set_ylabel('$x_2$');a.set_aspect('equal');fig.colorbar(im,ax=a,shrink=.8)
    fig.savefig(folder/'B7_coefficients_forcing.pdf');fig.savefig(folder/'B7_coefficients_forcing.png',dpi=220);plt.close(fig)

if __name__=='__main__':
    verify();plots()
