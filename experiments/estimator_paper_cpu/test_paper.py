import unittest
import numpy as np
from run import *
from functional import sweep,forward,stats
class TestPaper(unittest.TestCase):
    def test_seed_and_truth(self):
        x,t,g=mixture(rng_for("test"),64,128,2.3,"overlap")
        y,b,h=mixture(rng_for("test"),64,128,2.3,"overlap")
        np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(t,b)
        self.assertEqual(sum(t),16);self.assertEqual(len(x),64)
    def test_fits_and_gauge(self):
        x,t,g=mixture(rng_for("test2"),64,64,2.3,"separated")
        for method in METHODS:
            r=evaluate(x,(64,64),method,{},t,true_g=g*np.exp(1/1.3))
            self.assertNotEqual(r["status"],"error",r)
            self.assertTrue(np.isfinite(r["alpha"]))
            self.assertEqual(r["target"],"population" if method=="Silverstein" else "esd")
        r=evaluate(x,(64,64),"MLE_KS10",{},t)
        self.assertAlmostEqual(r["new_selected_trace_log_per_mode"],0.,places=10)
    def test_perturbation_and_erg(self):
        x,t,g=mixture(rng_for("test3"),64,128,2.2,"separated")
        r=evaluate(x,(64,128),"Slope_MP",{},t,omit=1)
        self.assertNotEqual(r["status"],"error",r)
        self.assertTrue(all(i>=1 for i in r["ids"]))
    def test_sweep_matches_explicit_reconstruction(self):
        rng=rng_for("functional")
        state={"0.weight":rng.normal(size=(8,12)),"0.bias":rng.normal(size=8),"2.weight":rng.normal(size=(5,8)),"2.bias":rng.normal(size=5),"4.weight":rng.normal(size=(3,5)),"4.bias":rng.normal(size=3)}
        x=rng.normal(size=(40,12));y=rng.integers(0,3,40)
        b,p=stats(forward(state,x),y)
        for j in (0,2):
            u,s,v=np.linalg.svd(state[f"{j}.weight"],full_matrices=False)
            rs=sweep(state,x,y,j,u,s,v,b,p)
            for k,r in enumerate(rs):
                w=(u[:,:k]*s[:k])@v[:k]
                q,_=stats(forward(state,x,(j,w)),y,p)
                self.assertAlmostEqual(q["nll"],r["nll"],places=9)
                self.assertAlmostEqual(q["accuracy"],r["accuracy"],places=9)
if __name__=="__main__":unittest.main()
