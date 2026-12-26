"""Frozen B9 (2026-12-24): coupled manufactured parabolic PDE.

Data API: operator(x), forcing(x,t), initial(x), boundary(x,t).
Only validation/tests call reference(x,t). Interior forcing uses analytic
product rules; it is not evaluated on boundary faces by the solver.
"""
import numpy as np

class B9:
    def __init__(self,d):
        if d<8: raise ValueError("B9 defined for d >= 8")
        self.d=d
    def operator(self,x):
        d=self.d
        z=x-np.roll(x,-1,axis=1)
        edge=.01*(1+.2*np.cos(z))
        diag=.05+edge+np.roll(edge,1,axis=1)
        off=-edge
        div=-.004*(np.sin(z)-np.roll(np.sin(z),1,axis=1))
        b=.1*np.sin(np.pi*np.roll(x,-1,axis=1))/np.sqrt(d)
        c=.1+.05*np.cos(x.sum(1)/np.sqrt(d))
        return diag,off,b-div,c
    def initial(self,x): return np.zeros(len(x))
    def boundary(self,x,t): return np.zeros((len(x),len(np.atleast_1d(t))))
    @staticmethod
    def mask(x): return np.prod(np.sqrt(15/8)*(1-x*x),axis=1)
    def reference(self,x,t):
        t=np.atleast_1d(t); d=self.d
        th=np.pi*(x+np.roll(x,-1,axis=1))[:,:,None]-(1+np.arange(1,d+1)/d)[None,:,None]*t
        ph=np.pi*(x-np.roll(x,-d//2,axis=1))[:,:,None]+2*t if d%2==0 else np.pi*(x-np.roll(x,-(d//2),axis=1))[:,:,None]+2*t
        s=np.cos(th).sum(1)/np.sqrt(d); r=np.sin(ph).sum(1)/np.sqrt(d)
        return self.mask(x)[:,None]*(-np.expm1(-t))*(1+.2*np.sin(s)+.15*np.cos(r))
    def forcing(self,x,t):
        if np.any(abs(x)>=1): raise ValueError("interior evaluation required")
        d=self.d;root=np.sqrt(d);m=d//2
        diag,off,k,c=self.operator(x)
        M=self.mask(x);q=-2*x/(1-x*x);q2=-2/(1-x*x)
        def action(v): return diag*v+off*np.roll(v,-1,axis=1)+np.roll(off*v,1,axis=1)
        def quad(v):return np.sum(v*action(v),axis=1)
        LM=-(diag*q2).sum(1)-2*(off*q*np.roll(q,-1,axis=1)).sum(1)+(k*q).sum(1)+c
        ke=k-2*action(q)
        S=np.pi*(x+np.roll(x,-1,axis=1));R=np.pi*(x-np.roll(x,-m,axis=1))
        omega=1+np.arange(1,d+1)/d
        out=[]
        for tt in np.atleast_1d(t):
            theta=S-omega*tt;phi=R+2*tt
            sn,cs=np.sin(theta),np.cos(theta);sr,cr=np.sin(phi),np.cos(phi)
            s=cs.sum(1)/root;r=sr.sum(1)/root
            ds=-np.pi*(sn+np.roll(sn,1,axis=1))/root
            dr=np.pi*(cr-np.roll(cr,m,axis=1))/root
            dss=-np.pi**2*(cs+np.roll(cs,1,axis=1))/root
            drr=-np.pi**2*(sr+np.roll(sr,m,axis=1))/root
            # A only couples cyclic neighbors. The other interactions have
            # distance floor(d/2), >=4; their mixed Hessian does not enter A:Hess.
            As=(diag*dss).sum(1)-2*np.pi**2*(off*cs).sum(1)/root
            Ar=(diag*drr).sum(1)
            H=1+.2*np.sin(s)+.15*np.cos(r)
            Ht=.2*np.cos(s)*(sn*omega).sum(1)/root-.3*np.sin(r)*cr.sum(1)/root
            grad=.2*np.cos(s)[:,None]*ds-.15*np.sin(r)[:,None]*dr
            AH=.2*(np.cos(s)*As-np.sin(s)*quad(ds))-.15*(np.sin(r)*Ar+np.cos(r)*quad(dr))
            h=-np.expm1(-tt)
            out.append(M*(np.exp(-tt)*H+h*(Ht+LM*H-AH+(ke*grad).sum(1))))
        return np.column_stack(out)
