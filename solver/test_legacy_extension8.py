"""Regression test: generalized formulas reproduce the unchanged V2 formulas
exactly for a constant-coefficient problem."""
import unittest
import numpy as np
from scipy import linalg as la
from benchmarks import PDE,sample
import extend_legacy8 as e
from combined_space import operator_space,source_space
from run import pool
class LegacyExtensionTests(unittest.TestCase):
    def test_legacy_equivalence(self):
        P=PDE(2,'nonseparable');x,w=sample(2,256,314);xv,_=sample(2,512,10313)
        F=lambda y:P.forcing_matrix(y,e.SNAPSHOTS)-P.lift_matrix(y,e.SNAPSHOTS)[1]
        Ffun=lambda ts:P.forcing_matrix(x,ts)-P.lift_matrix(x,ts)[1]
        ev,U=la.eigh(P.A)
        def terms(y):return [(-a,v) for a,v in zip(ev,U.T)],[(a,v) for a,v in zip(P.b,np.eye(P.d)) if a],P.c
        S,_,_=source_space(P,x,w,xv,314,fd_step=.001)
        S2,_,_,_=e.extended_source(P,x,w,xv,314,F,terms)
        O,_,_=operator_space(P,x,w,xv,314,7,12,Ffun,P.initial_x(x))
        O2=e.extended_oa(P,x,w,xv,314,Ffun,lambda y:pool(P,y,7,'sine'))
        for A,B in [(S,S2),(O,O2)]:
            self.assertEqual(A.rank,B.rank)
            for a,b in zip(A.arrays(),B.arrays()):np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-11)
if __name__=='__main__':unittest.main()
