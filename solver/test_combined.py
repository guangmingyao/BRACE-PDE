"""Tests of the extension; frozen tests remain in test_benchmarks.py."""
import unittest
import numpy as np
from scipy import linalg as la
from benchmarks import PDE,sample
from run import pool,orth,compress,strong
from combined_space import Space,join_spaces,operator_space,source_space,SNAPSHOTS,SHIFTS

class CombinedTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(9);self.n=60;self.w=np.linspace(.6,1.4,self.n)
        Q,_=la.qr(rng.normal(size=(self.n,6)),mode='economic');self.V=Q/np.sqrt(self.w[:,None]/self.n)
        self.L=rng.normal(size=self.V.shape);self.Vv=rng.normal(size=(24,6));self.Vb=np.zeros((8,6))
        self.S=Space(self.V[:,:2],self.L[:,:2],self.Vv[:,:2],self.Vb[:,:2]);self.O=Space(self.V[:,1:5],self.L[:,1:5],self.Vv[:,1:5],self.Vb[:,1:5])
    def test_union_nested_and_orthogonal(self):
        H,ns,no,_=join_spaces(self.S,self.O,self.w);self.assertEqual((H.rank,ns,no),(5,2,3));W=self.w[:,None]/self.n
        np.testing.assert_allclose(H.V.T@(W*H.V),np.eye(5),atol=1e-12)
        for X in [self.S,self.O]:
            C=H.V.T@(W*X.V)
            for a,b in zip(H.arrays(),X.arrays()):np.testing.assert_allclose(a@C,b,atol=1e-11)
    def test_cap_and_si_preservation(self):
        H,ns,no,_=join_spaces(self.S,self.O,self.w,3);self.assertEqual((H.rank,ns,no),(3,2,1));np.testing.assert_array_equal(H.V[:,:2],self.S.V)
        H,ns,no,_=join_spaces(self.S,self.O,self.w,1);self.assertEqual((H.rank,ns,no),(1,1,0))
    def test_empty_si_fallback(self):
        H,ns,no,_=join_spaces(None,self.O,self.w,3);self.assertEqual((ns,no),(0,3));np.testing.assert_array_equal(H.V,self.O.V[:,:3]);self.assertRaises(ValueError,join_spaces,None,None,self.w)
    def test_duplicate_columns(self):
        H,ns,no,_=join_spaces(self.S,self.S,self.w);self.assertEqual((H.rank,ns,no),(2,2,0))
    def test_existing_oa_equivalence(self):
        P=PDE(2,'heat');x,w=sample(2,128,42,'mixture');xv,_=sample(2,32,123,'mixture');F=lambda t:P.forcing_matrix(x,t)-P.lift_matrix(x,t)[1]
        H,_,na=operator_space(P,x,w,xv,42,3,4,F,P.initial_x(x));V,L,C=orth(*pool(P,x,3,'sine'),w);Vv=pool(P,xv,3,'sine')[0]@C
        sw=np.sqrt(w/len(w));S=F(SNAPSHOTS);B=la.lstsq(V*sw[:,None],S*sw[:,None],cond=1e-11)[0];_,s,U=la.svd(S*sw[:,None],full_matrices=False);S=S@U[s>s[0]*1e-9].T
        blocks=[B]+[la.lstsq((L+shift*V)*sw[:,None],S*sw[:,None],cond=1e-11)[0] for shift in SHIFTS];C=compress(V,np.column_stack(blocks),w,4)
        np.testing.assert_allclose(H.V,V@C,atol=1e-12);np.testing.assert_allclose(H.L,L@C,atol=1e-11);np.testing.assert_allclose(H.Vv,Vv@C,atol=1e-12);self.assertEqual(na,8*S.shape[1]);self.assertLess(np.max(abs(H.Vb)),1e-12)
    def test_si_empty_nonsmooth(self):
        P=PDE(2,'nonsmooth');x,w=sample(2,32,42,'sobol');S,q,_=source_space(P,x,w,x,42);self.assertIsNone(S);self.assertEqual(q,0)
    def test_single_slab_residual_nesting(self):
        # Synthetic orthogonal modes with known L action, zero initial value.
        S=Space(self.V[:,:1],2*self.V[:,:1],self.Vv[:,:1],self.Vb[:,:1]);O=Space(self.V[:,1:2],5*self.V[:,1:2],self.Vv[:,1:2],self.Vb[:,1:2]);H,*_=join_spaces(S,O,self.w)
        from scipy.special import roots_legendre
        q,wt=roots_legendre(12);t=(q+1)/2;wt=wt/2;F=lambda t:np.repeat((self.V[:,0]+self.V[:,1])[:,None],len(t),axis=1)
        def residual(X):
            Z,DZ,*_=strong(X.V,X.L,self.w,F,t,4,1,np.zeros(X.rank));return np.sqrt(np.sum(self.w[:,None]*wt*(F(t)-X.V@DZ-X.L@Z)**2)/self.n)
        self.assertLessEqual(residual(H),min(residual(S),residual(O))+1e-12)

if __name__=='__main__':unittest.main()
