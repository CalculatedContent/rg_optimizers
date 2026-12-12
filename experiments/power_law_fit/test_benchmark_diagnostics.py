"""Small deterministic regression checks; run with python -m unittest."""
import unittest
import numpy as np
from benchmark_diagnostics import (normalized_entropy,vector_entropy_profile,
    vector_entropy_metrics,spectral_selection_metrics,cdf_ks,bootstrap_mc_se,
    tail_classification_metrics)
from functional_audit import Eval

class DiagnosticsTests(unittest.TestCase):
    def test_entropy(self):
        np.testing.assert_allclose(normalized_entropy(np.eye(4),axis=0),0)
        np.testing.assert_allclose(normalized_entropy(np.ones((4,2)),axis=0),1)
        U=np.eye(4);V=np.eye(4)
        p=vector_entropy_profile(U,V)
        r=vector_entropy_metrics(p,(0,2))
        self.assertEqual(r['left_entropy_retained_count'],2)
        self.assertEqual(r['right_entropy_discarded_mean'],0.)
        self.assertEqual(r['left_entropy_all_high_pct'],0.)
        self.assertIsNone(vector_entropy_metrics(p,())['right_entropy_retained_mean'])

    def test_reconstruction(self):
        rng=np.random.default_rng(4)
        W=rng.normal(size=(7,5))
        U,s,V=np.linalg.svd(W,full_matrices=False)
        for ids in ((),(0,2),tuple(range(len(s)))):
            ix=np.array(ids,int)
            new=(U[:,ix]*s[ix])@V[ix,:]
            r=spectral_selection_metrics(s*s,ids)
            self.assertAlmostEqual(r['svd_relative_frobenius_error'],np.linalg.norm(W-new)/np.linalg.norm(W))
            self.assertAlmostEqual(r['svd_relative_operator_error'],np.linalg.norm(W-new,2)/np.linalg.norm(W,2))
            self.assertAlmostEqual(r['svd_discarded_energy_fraction']+r['svd_retained_energy_fraction'],1.)

    def test_ks_bootstrap_and_labels(self):
        self.assertAlmostEqual(cdf_ks([.25,.75]),.25)
        self.assertAlmostEqual(bootstrap_mc_se(.5,99),.05)
        r=tail_classification_metrics([1,0,1,0],(0,1))
        self.assertEqual(r['tail_precision'],.5)
        self.assertEqual(r['tail_recall'],.5)
        self.assertEqual(r['tail_false_positive_rate'],.5)

    def test_prediction_agreement(self):
        W=np.diag([2.,1.])
        U,s,V=np.linalg.svd(W,full_matrices=False)
        def fn(state):
            a=state['w.weight']
            return dict(norm=float(np.linalg.norm(a)),_predictions={'test':np.argmax(a,axis=1)})
        ev=Eval(fn,{'w.weight':W}); f=ev.intervention('w.weight',W,U,s,V)
        self.assertEqual(f((0,1))['test_prediction_agreement'],1.)
        self.assertEqual(f((0,))['test_prediction_agreement'],.5)
        self.assertEqual(f(())['functional_rank'],0)

    def test_audit_entropy_order(self):
        import comprehensive as c
        x=np.array([2.,4.,1.,3.])
        def fits(x,shape,loc,fast):
            return [dict(method='MLE',status='ok',k=1,alpha=2.,indices=[0])]
        p=dict(left=np.array([.1,.9,.2,.3]),right=np.array([.4,.8,.1,.2]),
               left_threshold=.7,right_threshold=.7)
        rows=c.audit(x,(4,4),None,dict(cohort='smoke'),np.random.default_rng(9),
                     9,entropy=p,fit_provider=fits)
        self.assertEqual(len(rows),2)
        self.assertAlmostEqual(rows[0]['left_entropy_retained_mean'],.9)
        self.assertAlmostEqual(rows[1]['left_entropy_retained_mean'],.3)
        self.assertAlmostEqual(rows[1]['svd_retained_energy_fraction'],.3)

if __name__=='__main__':unittest.main()
