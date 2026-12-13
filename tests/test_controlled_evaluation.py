import unittest
import numpy as np
from scripts.evaluate_controlled_campaign import overlap,statistics

class ControlledEvaluationTests(unittest.TestCase):
    def test_noninteger_regrid_conserves_mass(self):
        w=overlap(48,23);x=np.random.default_rng(15).normal(size=48)
        np.testing.assert_allclose(w.sum(1),1,atol=1e-14)
        self.assertAlmostEqual((w@x).mean(),x.mean(),places=14)
    def test_exact_integer_regrid(self):
        x=np.arange(400.)
        np.testing.assert_allclose(overlap(400,200)@x,x.reshape(200,2).mean(1),atol=1e-10)
    def test_seed_summary(self):
        result=statistics([1,2,3]);self.assertEqual(result['n'],3)
        self.assertEqual(result['mean'],2);self.assertEqual(result['sd'],1)
        self.assertLess(result['descriptive_t95_interval'][0],2)

if __name__=='__main__':unittest.main()
