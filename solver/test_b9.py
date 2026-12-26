import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import unittest
import numpy as np
from b9_data import B9
from b9_study import sample,bank,dictionary,product_features

def finite_action(p,x,f,h=1e-4):
    diag,off,bd,c=p.operator(x);u=f(x);out=c[:,None]*u
    for i in range(p.d):
        e=np.eye(p.d)[i]*h
        up,um=f(x+e),f(x-e)
        out-=diag[:,i,None]*(up-2*u+um)/h**2
        out+=bd[:,i,None]*(up-um)/(2*h)
        j=(i+1)%p.d;v=np.eye(p.d)[j]*h
        out-=2*off[:,i,None]*(f(x+e+v)-f(x+e-v)-f(x-e+v)+f(x-e-v))/(4*h*h)
    return out
class B9Tests(unittest.TestCase):
    def test_data(self):
        rng=np.random.default_rng(12)
        for d in [8,9,16]:
            p=B9(d);x=rng.uniform(-.7,.7,(20,d));t=.36;h=1e-4
            u=lambda y:p.reference(y,[t])
            fd=(p.reference(x,[t+h])-p.reference(x,[t-h]))/(2*h)+finite_action(p,x,u,h)
            f=p.forcing(x,[t]);self.assertLess(np.linalg.norm(fd-f)/np.linalg.norm(f),2e-6)
            self.assertTrue(np.all(p.reference(x,[0])==0))
            x[:,0]=1;self.assertTrue(np.all(p.reference(x,[t])==0))
    def test_ellipticity(self):
        p=B9(8);x=np.random.default_rng(14).uniform(-1,1,(10,8));diag,off,*_=p.operator(x)
        for d,e in zip(diag,off):
            A=np.diag(d)
            for i in range(8):A[i,(i+1)%8]=A[(i+1)%8,i]=e[i]
            eig=np.linalg.eigvalsh(A);self.assertGreaterEqual(eig[0],.05-1e-14);self.assertLessEqual(eig[-1],.098+1e-14)
    def test_mask_norm(self):
        x,w=sample(16,8192,1100)
        self.assertLess(abs(np.mean(w*B9.mask(x)**2)-1),.03)
    def test_dictionary_actions(self):
        p=B9(8);x=np.random.default_rng(20).uniform(-.6,.6,(20,8))
        for kind in ['fourier','poly']:
            modes=bank(8,kind)[:60]
            V,L=dictionary(p.operator,x,modes,kind)
            fd=finite_action(p,x,lambda y:dictionary(p.operator,y,modes,kind)[0])
            self.assertLess(np.linalg.norm(fd-L)/np.linalg.norm(L),2e-6)
    def test_product_actions(self):
        p=B9(8);rng=np.random.default_rng(17);x=rng.uniform(-.6,.6,(15,8));m=bank(8)[:50]
        U=rng.normal(size=(len(m),3))/np.sqrt(len(m))
        def val(y):
            V,L=dictionary(p.operator,y,m)
            return product_features(p.operator,y,m,V,L,U,3)
        V,L=val(x);fd=finite_action(p,x,lambda y:val(y)[0])
        self.assertLess(np.linalg.norm(fd-L)/np.linalg.norm(L),3e-6)
    def test_higher_product_degree_actions(self):
        p=B9(8);rng=np.random.default_rng(27);x=rng.uniform(-.55,.55,(12,8));m=bank(8)[:35]
        U=rng.normal(size=(len(m),3))/np.sqrt(len(m))
        for degree in (4,5):
            def val(y):
                V,L=dictionary(p.operator,y,m)
                return product_features(p.operator,y,m,V,L,U,degree)
            V,L=val(x)
            fd=finite_action(p,x,lambda y:val(y)[0])
            self.assertLess(np.linalg.norm(fd-L)/np.linalg.norm(L),5e-6)
if __name__=='__main__':unittest.main()
