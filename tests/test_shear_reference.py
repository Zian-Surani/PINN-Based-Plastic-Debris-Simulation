import unittest
from dataclasses import replace
import numpy as np
from config import make_experiment
from simulation.shear_reference import solve_shear
from simulation.separable_reference import solve_separable

class ShearReferenceTests(unittest.TestCase):
    def experiment(self):return make_experiment(length=1,width=1,horizon=.5,u=.4,diffusion=.02,nx=20,ny=8,n_times=6)
    def test_zero_shear_agrees_with_separable_limit(self):
        e=self.experiment();a=solve_shear(e,80,64,.005,0);b=solve_separable(e,80,.005)
        self.assertLess(np.linalg.norm(a['output_frames']-b['output_frames'])/np.linalg.norm(b['output_frames']),1e-4)
        self.assertLess(a['relative_balance'],1e-11)
    def test_shear_creates_nonseparable_field_and_balances(self):
        a=solve_shear(self.experiment(),80,32,.005,.3)
        self.assertGreater(a['rank_one_relative_defect_final'],.03)
        self.assertLess(a['relative_balance'],1e-11)
        self.assertGreater(a['minimum'],-1e-12)
    def test_rejects_underresolved_centered_advection(self):
        with self.assertRaises(ValueError):solve_shear(replace(self.experiment(),diffusion=.005),20,8,.01,.9)

if __name__=='__main__':unittest.main()
