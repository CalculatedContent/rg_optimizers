import unittest
import numpy as np
from compare import *
from weightwatcher.WW_silverstein import _population
class Tests(unittest.TestCase):
    def test_exact_population40(self):
        p=np.array([2.3,.25,0.,np.log(2.)])
        a,w=atoms(p,40);b,v=_population(p,np)
        np.testing.assert_allclose(a,b,rtol=1e-12);np.testing.assert_allclose(w,v,rtol=1e-12)
        a,w=atoms(p,40,True);self.assertEqual(len(a),41);self.assertAlmostEqual(float(w.sum()),1.)
        self.assertTrue(np.all(w>0))
    def test_finite_covariance_and_projection(self):
        x,t,m,lab,p=draw(64,128,2.3,.25,2.,"pareto",("test",))
        self.assertEqual(len(x),64);self.assertTrue(np.all(x>0))
        self.assertAlmostEqual(float(p.sum()),int(m.sum()),places=8)
        h,*_=draw(64,128,2.3,.25,2.,"pareto",("test2",),False)
        for method in METHODS:
            r=compare(method,x,(64,128),dict(truth_population_alpha=2.3,asymptotic_alpha=2.3,population_realized_rank=int(m.sum())),h,projection=p)
            self.assertNotEqual(r["status"],"error",r)
            self.assertEqual(r["target"],"population" if method=="Silverstein" else "esd")
            if r["k"]>0:self.assertTrue(0<=r["heldout_full_ks"]<=1)
    def test_variant_and_omit(self):
        x,*_=draw(64,128,2.3,.25,2.,"pareto",("variant",))
        r=compare("Silverstein_40_multistart",x,(64,128),{})
        self.assertNotEqual(r["status"],"error",r);self.assertEqual(len(r["attempts"]),3)
        r=compare("Silverstein",x,(64,128),{},omit=1)
        self.assertNotEqual(r["status"],"error",r);self.assertAlmostEqual(r["q"],63/128)
    def test_reference_rank(self):
        from real import ref_rank
        rows=[dict(rank=k,passes=k>=10) for k in range(17)]
        self.assertEqual(ref_rank(rows,16,True),(10,10,"exhaustive"))
        self.assertEqual(ref_rank(rows,16,False),(16,16,"fixed_stride8"))
if __name__=="__main__":unittest.main()
