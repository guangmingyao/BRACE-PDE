import unittest
import numpy as np
from scipy.special import roots_legendre
from b8_data import Data,prepare,K,Q,extension,sample,gauss_actions
from block_auxiliary import Block,dictionary,values
from reference_profiles import b8
class Tests(unittest.TestCase):
    def test_reference(self):
        rng=np.random.default_rng(5)
        for d in [2,8,16,100]:
            P=Data(d);x=rng.uniform(-1,1,(12,d));data,ref=prepare(P,x)
            t=np.array([0.,.3,1.])
            exact=np.column_stack([b8(s,x)*np.exp(-P.J*P.logscale) for s in t])
            np.testing.assert_allclose(ref(t),exact,rtol=5e-12,atol=1e-200)
            np.testing.assert_allclose(data(t)[0][:,0],exact[:,0],rtol=5e-10,atol=1e-13)
    def test_boundary(self):
        rng=np.random.default_rng(8)
        for d in [2,8,100]:
            P=Data(d);x=rng.uniform(-1,1,(30,d));x[:,3%d]=1
            data,ref=prepare(P,x);t=np.array([0.,.31,1.])
            np.testing.assert_allclose(data(t)[0],ref(t),rtol=5e-10,atol=2e-13)
            with self.assertRaises(ValueError):P.trace(.5,np.zeros((1,d)))
    def test_source_derivatives(self):
        rng=np.random.default_rng(5);P=Data(2);x=rng.uniform(-.7,.7,(20,2));h=1e-4;t=.37
        c,ct=P.coefficients(t);G,F=prepare(P,x)[0]([t]);G=G[:,0];F=F[:,0]
        def g(x,t):return prepare(P,x)[0]([t])[0][:,0]
        dt=(g(x,t+h)-g(x,t-h))/(2*h);L=-K.sum()*G
        for i in range(2):
            e=np.eye(2)[i]*h;v1=g(x+e,t);v2=g(x-e,t)
            L-=K[i]*x[:,i]*(v1-v2)/(2*h)+.5*Q[i,i]*(v1-2*G+v2)/h**2
        a=np.eye(2)[0]*h;b=np.eye(2)[1]*h
        L-=Q[0,1]*(g(x+a+b,t)-g(x+a-b,t)-g(x-a+b,t)+g(x-a-b,t))/(4*h*h)
        np.testing.assert_allclose(F,-dt-L,rtol=1e-4,atol=1e-6)
    def test_block_action(self):
        B=Block(14);x=B.X;f=x[:,0]**2*x[:,1]+x[:,1]**3
        true=-Q[0,0]*x[:,1]-3*Q[1,1]*x[:,1]-2*Q[0,1]*x[:,0]-K[0]*2*x[:,0]**2*x[:,1]-K[1]*x[:,1]*(x[:,0]**2+3*x[:,1]**2)-K.sum()*f
        np.testing.assert_allclose(B.L@f,true,atol=3e-9)
        P=Data(8);C,_=dictionary(P,B,3,[.01,.1]);rng=np.random.default_rng(123);x=rng.uniform(-1,1,(30,8));x[:,0]=1
        V,L=values(P,B,C,x);self.assertLess(np.max(abs(V)),1e-10)
    def test_sampling(self):
        P=Data(8);x,w=sample(P,16384,42);self.assertTrue(np.all(np.isfinite(w)));self.assertTrue(np.all(w>0));self.assertLess(abs(np.mean(w)-1),.06)
if __name__=='__main__':unittest.main()
