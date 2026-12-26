import unittest
import numpy as np
from scipy.special import roots_legendre
from resolvent_study import (quadrature,rational_weights,cheb_operator,
    factor_coefficients,raw_values,values,defects,transformed,action_matrix,identity_action,
    masked_transport_sample,hybrid_sample,operator_aware_sample,sampled_spectrum,recover)
from b6_reference import B6
from sampled_resolvent import resolvent_blocks
from run_combined import strong

class TestResolvent(unittest.TestCase):
    def test_scalar_weights(self):
        s,wt=quadrature(36)
        for kernel in ['power','cayley']:
            W,labels=rational_weights(s,wt,[4.,16.],8,kernel)
            lam=3.
            result=np.exp(-lam*s)@W
            expected=np.array([(sig/(sig+lam))**j if kernel=='power' else
                sig/(sig+lam)*((lam-sig)/(lam+sig))**(j-1) for sig,j in labels])
            np.testing.assert_allclose(result,expected,atol=2e-12)
    def test_cheb_operator(self):
        x,L=cheb_operator(32,.02,.6)
        g=1-x*x
        np.testing.assert_allclose(L@g[1:-1],.04-1.2*x[1:-1],atol=1e-11)
    def test_resolvent_defects(self):
        P=B6(2);s,wt=quadrature(16);W,labels=rational_weights(s,wt,[4.,16.],4,'cayley')
        C=factor_coefficients(P,96,s);rng=np.random.default_rng(7)
        x=rng.uniform(-1,1,(128,2));raw=raw_values(P,x,C);V,L=values(raw,W)
        self.assertLess(defects(V,L,labels,np.ones(len(x)),'cayley').max(),1e-6)
        T=rng.normal(size=(V.shape[1],3))
        v,l=transformed(raw,W,T)
        np.testing.assert_allclose(v,V@T,atol=2e-13)
        np.testing.assert_allclose(l,L@T,atol=2e-11)
        li=identity_action(raw,W,T,action_matrix(labels,'cayley'))
        np.testing.assert_allclose(li,l,atol=1e-6)
        x[:,0]=1.;rv,_=values(raw_values(P,x,C),W)
        self.assertLess(np.max(np.abs(rv)),1e-10)
    def test_generic_auxiliary(self):
        V=np.eye(3);L=np.diag([1.,2.,3.]);g=np.ones((3,1))
        C,err=resolvent_blocks(V,L,np.ones(3),g,[4.],4)
        expected=np.column_stack([4/(4+np.diag(L))*((np.diag(L)-4)/(np.diag(L)+4))**j for j in range(4)])
        np.testing.assert_allclose(C,expected,atol=1e-13)
        self.assertLess(err.max(),1e-13)
    def test_transport_sampling(self):
        P=B6(8)
        for sampler in (masked_transport_sample,hybrid_sample,operator_aware_sample):
            x,w=sampler(P,8192,42)
            self.assertTrue(np.all((x>=-1)&(x<=1)&np.isfinite(x)))
            self.assertTrue(np.all(w>0))
            self.assertLess(abs(np.mean(w*P.initial_x(x)**2)-1),.03)
    def test_spectrum(self):
        V=np.eye(3);L=np.diag([1.,2.,3.])
        self.assertAlmostEqual(sampled_spectrum(V,L,np.ones(3))[0],1.)
        self.assertAlmostEqual(sampled_spectrum(V,L,np.ones(3))[1],1.)
    def test_recovery(self):
        V=np.ones((10,1));L=2*V;w=np.ones(10);t=np.linspace(0,1,30)
        F=lambda tt:np.ones((10,len(tt)))
        Z,DZ=recover(V,L,w,F,t,6,16,1.)
        a,b,*_=strong(V,L,w,F,t,6,16,np.zeros(1))
        np.testing.assert_array_equal(Z,a);np.testing.assert_array_equal(DZ,b)
        Z,DZ=recover(V,L,w,F,t,6,16,2.)
        np.testing.assert_allclose(Z[0],(1-np.exp(-2*t))/2,atol=1e-9)
if __name__=='__main__':unittest.main(verbosity=2)
