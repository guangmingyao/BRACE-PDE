import unittest
import numpy as np
from benchmarks import PDE, CASES, sample, spatial_modes
from run import pool, strong, galerkin, orth
class Tests(unittest.TestCase):
 def test_data(self):
  for case in CASES:
   for d in (1,2,3,8):
    P=PDE(d,case);x,_=sample(d,8,12,'sobol');t=.23;z=np.column_stack([np.full(len(x),t),x]);np.testing.assert_allclose(P.forcing(z),P.forcing_matrix(x,[t])[:,0],rtol=1e-12,atol=1e-10)
    np.testing.assert_allclose(P.exact_matrix(x,[0])[:,0],P.initial_x(x),rtol=1e-12,atol=1e-10)
 def test_pde_fd(self):
  for case in CASES:
   P=PDE(3,case);x=np.random.default_rng(2).uniform(-.6,.6,(10,3));t=.27;h=2e-4;u=lambda y,s:P.exact_matrix(y,[s])[:,0];v=u(x,t);r=(u(x,t+h)-u(x,t-h))/(2*h)+P.c*v
   for i,ei in enumerate(np.eye(3)):
    r-=P.A[i,i]*(u(x+h*ei,t)-2*v+u(x-h*ei,t))/h**2;r+=P.b[i]*(u(x+h*ei,t)-u(x-h*ei,t))/(2*h)
    for j,ej in enumerate(np.eye(3)[:i]):
     r-=2*P.A[i,j]*(u(x+h*(ei+ej),t)-u(x+h*(ei-ej),t)-u(x+h*(-ei+ej),t)+u(x-h*(ei+ej),t))/(4*h*h)
   f=P.forcing_matrix(x,[t])[:,0];self.assertLess(np.linalg.norm(r-f)/max(np.linalg.norm(f),np.linalg.norm(v),1),2e-4,case)
 def test_traces(self):
  for case in CASES:
   P=PDE(3,case);x,_=sample(3,16,23,'sobol');x[:,1]=1;t=np.array([0.,.4,1.]);Y=P.exact_matrix(x,t);g=P.boundary(np.column_stack([np.repeat(t,16),np.tile(x,(3,1))])).reshape(3,16).T
   np.testing.assert_allclose(Y,g,atol=1e-10)
 def test_pool_operator(self):
  P=PDE(3,'correlated');x=np.random.default_rng(3).uniform(-.6,.6,(6,3));h=1e-4
  for kind in ('single','multi','sine'):
   V,L=pool(P,x,3,kind);r=P.c*V.copy();u=lambda y:pool(P,y,3,kind)[0]
   for i,ei in enumerate(np.eye(3)):
    r-=P.A[i,i]*(u(x+h*ei)-2*V+u(x-h*ei))/h**2;r+=P.b[i]*(u(x+h*ei)-u(x-h*ei))/(2*h)
    for j,ej in enumerate(np.eye(3)[:i]):r-=2*P.A[i,j]*(u(x+h*(ei+ej))-u(x+h*(ei-ej))-u(x+h*(-ei+ej))+u(x-h*(ei+ej)))/(4*h*h)
   self.assertLess(np.linalg.norm(L-r)/max(1,np.linalg.norm(L)),1e-5)
 def test_mixture(self):
  x,w=sample(3,16384,1);self.assertLess(abs(np.mean(w)-1),.005);self.assertLess(abs(np.mean(w*x[:,0]**2)-1/3),.005)
 def test_time_solvers(self):
  x,w=sample(1,64,1);V=np.ones((64,1));L=3*V;t=np.linspace(0,1,101);F=lambda t:np.ones((len(x),len(t)));ref=(1-np.exp(-3*t))/3
  Z,*_=strong(V,L,w,F,t,6,4,np.zeros(1));self.assertLess(np.max(abs(Z[0]-ref)),1e-6)
  Z,*_=galerkin(V,L,w,F,t,np.zeros(1),512);self.assertLess(np.max(abs(Z[0]-ref)),3e-6)
if __name__=='__main__':unittest.main()
