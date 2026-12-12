"""Deterministic smoke tests; not a performance claim."""
import unittest
import numpy as np
import estimators as e
import grid

class TestEstimators(unittest.TestCase):
    def test_gate_exact_clauset_limit(self):
        rng=np.random.default_rng(81)
        bulk=np.linalg.svd(rng.normal(size=(100,200))/np.sqrt(200),compute_uv=False)**2
        u=(np.arange(30)+.5)/30
        tail=6*(1-u)**(-1/1.3)
        x=np.sort(np.r_[bulk,tail])
        a=1+len(tail)/np.log(tail/tail.min()).sum()
        ref=dict(k=30,alpha=a,ks=.05,tail_onset=tail.min())
        g=e.gap_gate(x,(130,200),ref)
        self.assertTrue(g['gap_gate'],g)
        r=e.gap_result(dict(method='new',alpha=3.4,k=20,status='ok'),ref,g)
        self.assertEqual(r['alpha'],a)
        self.assertEqual(r['indices'],list(range(30)))
        self.assertEqual(r['ungated_alpha'],3.4)

    def test_panel_and_scale(self):
        rng=np.random.default_rng(911)
        x=np.sort(np.r_[np.linalg.svd(rng.normal(size=(26,64))/8,compute_uv=False)**2,
                         .8*(1+rng.pareto(1.2,14))])
        rows=e.fit_all(x,(40,64))
        self.assertEqual(tuple(r['method'] for r in rows),e.METHODS)
        self.assertEqual(len(e.NEW),10)
        self.assertEqual(len(e.BASELINES),3)
        self.assertEqual(len(set(e.METHODS)),16)
        self.assertEqual(rows[0]['status'],'ok')
        for r in rows:
            self.assertTrue(all(0<=i<len(x) for i in r.get('posterior_indices',r.get('indices',[]))),r)
            if r['method'] in e.NEW:
                self.assertNotEqual(r['status'],'error',r)
            if r.get('alpha') is not None:self.assertTrue(np.isfinite(r['alpha']),r)
        self.assertTrue(any(r['method']=='soft_mp_mle' and r.get('optimizer_evaluations',0)>0 or r['method']=='soft_mp_mle' and r.get('gap_gate') for r in rows),rows)
        r=e.mle_reference(x);scaled=e.mle_reference(7*x)
        self.assertAlmostEqual(r['alpha'],scaled['alpha'])
        self.assertEqual(r['k'],scaled['k'])

    def test_mixture_cdf(self):
        x=np.geomspace(1e-7,1e7,3000)
        for fam in ('sharp','soft'):
            F,b,d,*_=e.mixture(x,[2.3,0,.3,0,.5],(64,128),fam)
            self.assertTrue(np.all(np.diff(F)>=-1e-9))
            self.assertLess(F[0],1e-6);self.assertGreater(F[-1],.999)
            self.assertTrue(np.all(b+d>=0))

if __name__=='__main__':unittest.main()
