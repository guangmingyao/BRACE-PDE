"""Regression tests for v2 orchestration and FD argument propagation."""
import csv, json, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from benchmarks import PDE, sample
from combined_space import source_space
from compare_four import settings
from report_four import report

class V2Tests(unittest.TestCase):
    def test_fd_default_and_operator_only_change(self):
        x,w=sample(3,128,42);xv,_=sample(3,32,45)
        S,_,_=source_space(PDE(3,'reaction'),x,w,xv,42)
        T,_,_=source_space(PDE(3,'reaction'),x,w,xv,42,fd_step=2e-5)
        U,_,_=source_space(PDE(3,'reaction'),x,w,xv,42,fd_step=1e-3)
        for a,b in zip(S.arrays(),T.arrays()):np.testing.assert_array_equal(a,b)
        for a,b in ((S.V,U.V),(S.Vv,U.Vv),(S.Vb,U.Vb)):np.testing.assert_array_equal(a,b)
        self.assertGreater(np.linalg.norm(S.L-U.L),0)
    def settings(self,study,**kw):
        a=SimpleNamespace(dims=[8],cases=['nonseparable'],seeds=[42],levels=['fine'],study=study,validation=2048,validation_time=128,sampler='mixture',max_coeff=1200,degree=None,time_degree=None,slabs=None,steps=None,rank=None,fd_step=2e-5,fd_steps=[2e-5,1e-3],points=1024,configs=['A','B','C','D'],spectra=False)
        for k,v in kw.items():setattr(a,k,v)
        return list(settings(a))
    def test_legacy_defaults(self):
        j=self.settings('main')[0]
        self.assertEqual([j[k] for k in ('degree','time_degree','slabs','steps','rank','fd_step','N')],[7,6,16,512,12,2e-5,1024])
    def test_fd_study_and_overrides(self):
        jobs=self.settings('fd-step',time_degree=8,slabs=32)
        self.assertEqual(len(jobs),4);self.assertEqual({j['config'] for j in jobs},{'C','D'})
        self.assertEqual({j['fd_step'] for j in jobs},{2e-5,1e-3});self.assertTrue(all(j['time_degree']==8 and j['slabs']==32 for j in jobs))
    def test_sampling_override_does_not_collapse_sweep(self):
        jobs=self.settings('sampling',configs=['D']);self.assertEqual([j['N'] for j in jobs],[1024,2048,4096])
    def test_report_reclassifies_false_success_and_separates_fd(self):
        jobs=self.settings('fd-step',configs=['C'])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'records').mkdir();(root/'plan.json').write_text(json.dumps({'jobs':jobs}))
            for i,e in enumerate([1e39,1e-6]):(root/'records'/f'{i:05d}.json').write_text(json.dumps({'status':'ok','relative_rms':e,'setup_plus_recovery_seconds':1.0}))
            report([root],root/'report')
            with (root/'report'/'all_records.csv').open() as f:r=list(csv.DictReader(f))
            self.assertEqual([x['status'] for x in r],['numerical_divergence','ok'])
            with (root/'report'/'summary.csv').open() as f:r=list(csv.DictReader(f))
            self.assertEqual(len(r),2);self.assertEqual([x['completed'] for x in r],['0','1'])

if __name__=='__main__':unittest.main()
