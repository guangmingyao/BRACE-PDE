import unittest
import numpy as np
from scipy import linalg as la
from b7_solver import B7,RidgeDictionary,mask_actions,sample,tilted_sample,projected_distribution,select_basis
from b7_moment import moment_gram,MomentQuadrature
from reference_profiles import b7_parts,b7

class TestB7(unittest.TestCase):
    def test_unchanged_reference_and_forcing(self):
        rng=np.random.default_rng(42)
        for d in [2,3,8]:
            P=B7(d);x=rng.uniform(-1,1,(30,d));x[:2,0]=[-1,1];x[2,1]=1
            for t in [0,.31,1]:
                exact,f,_=b7_parts(t,x)
                np.testing.assert_allclose(P.reference(x,np.array([t]))[:,0],exact,atol=1e-13)
                np.testing.assert_allclose(P.forcing_provider(x)(np.array([t]))[:,0],f,atol=1e-10,rtol=1e-12)
                self.assertTrue(np.all(exact[:3]==0))
    def test_operator_and_trace(self):
        P=B7(3);D=RidgeDictionary(P,.2,7);rng=np.random.default_rng(88)
        x=rng.uniform(-.7,.7,(20,3));a,ap=P.coefficients(x);c=rng.normal(size=D.size);h=2e-5
        fun=lambda z:D.eval(z)[0]@c
        val=fun(x);lap=0
        for e in np.eye(3):lap+=(fun(x+h*e)-2*val+fun(x-h*e))/h**2
        dv=(fun(x+h*P.v)-fun(x-h*P.v))/(2*h)
        dvv=(fun(x+h*P.v)-2*val+fun(x-h*P.v))/h**2
        L=-a*lap-.3*dvv-ap*dv
        np.testing.assert_allclose(D.eval(x)[1]@c,L,rtol=3e-5,atol=1e-4)
        x[:,0]=1;self.assertEqual(np.max(abs(D.eval(x)[0])),0.)
    def test_fft_gram_brute_force(self):
        for d,n in [(2,11),(3,9),(4,7)]:
            P=B7(d);xx=-1+(np.arange(n)+.5)*2/n;idx=np.indices((n,)*d).reshape(d,-1).T;x=xx[idx]
            M,lap,dv,dvv,_=mask_actions(x,P.v);R=np.column_stack([M,lap,dv,dvv])
            brute=np.zeros((d*(n-1)+1,4,4))
            np.add.at(brute,idx.sum(1),R[:,:,None]*R[:,None,:]/n**d)
            z,G=moment_gram(d,n)
            np.testing.assert_allclose(G,brute,atol=3e-13,rtol=5e-13)
    def test_quadrature_operator_load(self):
        d=3;n=32;P=B7(d);D=RidgeDictionary(P,.2,7)
        xx=-1+(np.arange(n)+.5)*2/n;x=np.stack(np.meshgrid(xx,xx,xx,indexing='ij'),axis=-1).reshape(-1,d)
        V,L=D.eval(x);F=P.forcing_provider(x)(np.array([.1,.6,1.]))
        Q=MomentQuadrature(d,n,drop=0.);v,l=Q.dictionary(D);f=Q.forcing(np.array([.1,.6,1.]))
        np.testing.assert_allclose(v.T@v,V.T@V/len(x),atol=1e-12,rtol=1e-11)
        np.testing.assert_allclose(v.T@l,V.T@L/len(x),atol=1e-11,rtol=1e-10)
        np.testing.assert_allclose(l.T@l,L.T@L/len(x),atol=1e-9,rtol=1e-10)
        np.testing.assert_allclose(l.T@f,L.T@F/len(x),atol=1e-9,rtol=1e-10)
        np.testing.assert_allclose(f.T@f,F.T@F/len(x),atol=1e-8,rtol=1e-10)
    def test_integral_moments(self):
        for d in [2,8,100]:
            n=512;_,G=moment_gram(d,n);S=G.sum(0)
            # Compare against exact discrete midpoint moments, not a fixed absolute
            # tolerance on continuous moments whose quadrature error grows with d.
            x=-1+(np.arange(n)+.5)*2/n;c=np.sqrt(15/8)
            f=np.array([c*(1-x*x),-2*c*x,np.full(n,-2*c)])
            K=f@f.T/n
            exact=[K[0,0]**d,d*K[0,2]*K[0,0]**(d-1),K[1,1]*K[0,0]**(d-1)+(d-1)*K[0,1]**2*K[0,0]**(d-2),d*K[2,2]*K[0,0]**(d-1)+d*(d-1)*K[0,2]**2*K[0,0]**(d-2)]
            np.testing.assert_allclose([S[0,0],S[0,1],S[2,2],S[1,1]],exact,rtol=1e-12,atol=1e-10)
            self.assertLess(abs(S[0,0]-1),2e-8)
            _,G2=moment_gram(d,1024)
            self.assertLess(abs(G2.sum(0)[0,1]+2.5*d),abs(S[0,1]+2.5*d)/3.)
    def test_sampler(self):
        for fn in (lambda d,n,s:sample(d,n,s,'value'),lambda d,n,s:sample(d,n,s,'operator'),tilted_sample):
            x,w=fn(8,8192,42);P=B7(8);M,_,_,_,_=mask_actions(x,P.v)
            self.assertTrue(np.isfinite(w).all() and (w>0).all())
            self.assertTrue((np.abs(x)<=1).all())
            self.assertLess(abs(np.mean(w*M*M)-1),.03)
    def test_distribution(self):
        z,m=projected_distribution(100,256)
        self.assertAlmostEqual(m.sum(),1.)
        self.assertAlmostEqual(z@m,0.,places=11)
        self.assertAlmostEqual((z*z)@m,1/7,places=7)
if __name__=='__main__':unittest.main(verbosity=2)
