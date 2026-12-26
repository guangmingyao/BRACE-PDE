"""Tests for shared orchestration (not only the inherited component tests)."""
import unittest
import numpy as np
from numpy.testing import assert_allclose
from framework import svd_basis,shifted,source_span,assess,DataContext,Candidate,time_grid
from backends import original_bank
from benchmarks import PDE

class TestFramework(unittest.TestCase):
    def test_scalar_shifted_power_and_cayley(self):
        x=np.linspace(-1,1,40);V=np.column_stack([np.sin(np.pi*(x+1)/2),np.sin(np.pi*(x+1))])
        lam=np.array([2.,7.]);L=V*lam;S=V@np.array([[1.],[2.]])
        for kind in ['power','cayley']:
            B,tr,va=shifted(V,L,np.ones(len(V)),S,[3.],4,kind,S,V,L,np.ones(len(V)))
            expected=np.array([1.,2.])*3/(lam+3)
            for j in range(4):
                assert_allclose(B[:,j],expected,atol=2e-13)
                expected*= (3 if kind=='power' else lam-3)/(lam+3)
            self.assertLess(max(tr,va),1e-12)
    def test_graph_compression(self):
        V=np.arange(20.).reshape(10,2);L=2*V;V=np.column_stack([V,V[:,0],np.zeros(len(V))]);L=2*V
        C=svd_basis(V,L,np.ones(10),4,.03)
        self.assertEqual(C.shape,(4,2))
        A=np.vstack([V@C,.03*L@C])/np.sqrt(10)
        assert_allclose(A.T@A,np.eye(2),atol=1e-12)
    def test_exact_recovery_and_projection_initial(self):
        x=np.linspace(-1,1,64);V=np.cos(np.pi*x[:,None]/2);w=np.ones(len(x));L=V*2
        t,wt=time_grid(32);g=np.zeros((len(x),len(t)))
        f=lambda tt:np.broadcast_to(2*V,(len(x),len(tt)))
        ran=lambda:V*(1+.5*np.exp(-2*t))
        ctx=DataContext('test',1,11,w,w,t,wt,f,f(t),g,1.5*V[:,0],1.5*V[:,0],ran,len(x),len(x),'test')
        ca=Candidate('test',V,L,V,L,np.zeros((2,1)),'test')
        for grading in (1.,2.):
            o=assess(ctx,ca,1,8,16,grading=grading)
            self.assertLess(o['relative_rms'],1e-11);self.assertLess(o['initial_error_relative'],1e-13);self.assertEqual(o['boundary_correction_max'],0.)
    def test_nonsmooth_axis_bank(self):
        m=original_bank(PDE(8,'nonsmooth'),7,True)
        self.assertIn(((0,256),),m)
        self.assertNotIn(((1,256),),m)
if __name__=='__main__':unittest.main()
