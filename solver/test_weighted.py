import unittest
import numpy as np
from scipy.special import roots_legendre
from b8_data import Data,K,Q
from weighted_pilot import SIG,PREC,equilibrium_loginv
from moment_solver import inner,pivot_root
from direct_actions import laplace_nodes,focused_sample,build,evaluate,raw_sources,defects
from block_auxiliary import Block

class WeightedTests(unittest.TestCase):
    def test_stationary_covariance(self):
        np.testing.assert_allclose(K[:,None]*SIG+SIG*K[None,:],Q,atol=1e-15)
        self.assertGreater(np.linalg.eigvalsh(SIG)[0],0)
    def test_stationary_energy_identity(self):
        # v=(1-x²)(1-y²)(1+.2x-.1y); numerical derivatives agree with analytic.
        B=Block(12);z,w=roots_legendre(40);x=np.stack(np.meshgrid(z,z,indexing='ij'),-1).reshape(-1,2);ww=np.outer(w,w).ravel()/4
        def v(x):a,b=x.T;return (1-a*a)*(1-b*b)*(1+.2*a-.1*b)
        a,b=x.T;h=1+.2*a-.1*b
        grad=np.column_stack([-2*a*(1-b*b)*h+.2*(1-a*a)*(1-b*b),-2*b*(1-a*a)*h-.1*(1-a*a)*(1-b*b)])
        from numpy.polynomial.chebyshev import chebvander
        M=(chebvander(a,B.n)[:,:,None]*chebvander(b,B.n)[:,None,:]).reshape(len(a),-1)
        Lv=M@B.cheb((B.L@v(B.X))[:,None]);inv=np.exp(equilibrium_loginv(x));g=grad+v(x)[:,None]*(x@PREC)
        lhs=np.dot(ww*inv*v(x),Lv[:,0]);rhs=.5*np.sum(ww*inv*np.einsum('ni,ij,nj->n',g,Q,g))
        np.testing.assert_allclose(lhs,rhs,rtol=1e-11,atol=1e-11)
    def test_product_gram(self):
        P=Data(6);rng=np.random.default_rng(24);n=4;r=2
        A=tuple(rng.normal(size=(n,r)) for _ in range(3));B=tuple(rng.normal(size=(n,r)) for _ in range(2));w=rng.random(n);w/=w.sum()
        def evalpairs(A,ids):
            import itertools
            ans=np.zeros(r)
            for marks in itertools.permutations(range(P.J),len(A)-1):
                term=np.ones(r)
                for j in range(P.J):term*=A[marks.index(j)+1 if j in marks else 0][ids[j]]
                ans+=term
            return ans
        import itertools
        direct=np.zeros((r,r))
        for ids in itertools.product(range(n),repeat=P.J):
            direct+=np.outer(evalpairs(A,ids),evalpairs(B,ids))*np.prod(w[list(ids)])
        np.testing.assert_allclose(inner(P,A,B,w,np.float64),direct,rtol=1e-12,atol=1e-12)
    def test_pivot_root(self):
        rng=np.random.default_rng(23);X=rng.normal(size=(7,13));R,err=pivot_root(X.T@X,1e-13)
        np.testing.assert_allclose(R.T@R,X.T@X,rtol=1e-11,atol=1e-11)
    def test_laplace_quadrature(self):
        import math
        for sig in (1.,8.,64.):
            s,w=laplace_nodes([1.,8.,64.],6)
            for lam in (.2,10.,300.):
                for k in [1,2,4]:
                    a=np.sum(w*sig*np.exp(-(sig+lam)*s)*(sig*s)**(k-1))/math.factorial(k-1)
                    np.testing.assert_allclose(a,(sig/(sig+lam))**k,rtol=2e-8)
    def test_direct_shift(self):
        P=Data(2);B=Block(24);x,w=focused_sample(P,1024,33);C,A,lab,n=build(P,B,np.array([0.,.5,1.]),[2.,16.],2,4)
        V,L=evaluate(P,B,C,A,x);F=raw_sources(P,x,np.array([0.,.5,1.]))
        self.assertLess(max(defects(V,L,F,w,[2.,16.],2)),.005)
        self.assertLess(abs(w.mean()-1),.05)
if __name__=='__main__':unittest.main()
