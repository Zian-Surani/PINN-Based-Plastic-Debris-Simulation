"""Independent mathematical checks supporting the manuscript propositions."""
import unittest
import numpy as np
from scipy.integrate import quad
from config import make_experiment
from simulation.finite_volume import fluxes,timestep_limit

class EvidenceIdentities(unittest.TestCase):
    def test_arbitrary_positive_field_step_budget_and_positivity(self):
        rng=np.random.default_rng(20261124)
        for u,D in [(0.,.5),(.2,0.),(.2,.5)]:
            e=make_experiment(length=10,width=3,u=u,diffusion=D,nx=31,ny=13)
            c=rng.lognormal(0,2,(e.nx,e.ny));dt=timestep_limit(e)
            jx,jy=fluxes(c,e)
            new=c-dt*(np.diff(jx,axis=0)/e.dx+np.diff(jy,axis=1)/e.dy)
            export=dt*(jx[-1].sum()-jx[0].sum())*e.dy
            self.assertGreaterEqual(float(new.min()),0.)
            self.assertAlmostEqual(float((new.sum()-c.sum())*e.dx*e.dy+export),0.,places=10)
    def test_residual_budget_identity_for_manufactured_field(self):
        # C=A exp(-lambda t)(1-cos(pi x/L))/2, uniform in y.
        A,L,W,u,D,lam,T=.003,20.,4.,.7,.2,.03,7.
        M0=A*L*W/2
        E=M0*(np.exp(-lam*T)-1)+u*W*A*(1-np.exp(-lam*T))/lam
        def integrated_R(t):
            def residual(x):
                f=(1-np.cos(np.pi*x/L))/2
                fx=np.pi/(2*L)*np.sin(np.pi*x/L)
                fxx=np.pi**2/(2*L**2)*np.cos(np.pi*x/L)
                return A*np.exp(-lam*t)*(-lam*f+u*fx-D*fxx)
            return W*quad(residual,0,L,epsabs=1e-12)[0]
        residual_integral=quad(integrated_R,0,T,epsabs=1e-12)[0]
        self.assertAlmostEqual(E,residual_integral,places=12)
    def test_gate_and_flattening_identities_across_boundary_scales(self):
        # Independent analytic expressions, including values beyond fitted cases.
        for e in np.geomspace(1e-5,.02,21):
            end=np.exp(-1/e);B=1-end-end/e;A=1+end-2*e*(1-end)
            x=np.linspace(0,1,1001)
            g=(-np.expm1(-x/e)-x*end/e)/B
            gprime=(np.exp(-x/e)-end)/(e*B)
            sprime=(1-np.exp(-x/e))*(1-np.exp(-(1-x)/e))/A
            self.assertGreater(A,0);self.assertGreater(B,0)
            self.assertGreaterEqual(float(g.min()),0);self.assertLessEqual(float(g.max()),1+1e-14)
            self.assertGreaterEqual(float(gprime.min()),0)
            self.assertEqual(float(sprime[0]),0);self.assertEqual(float(sprime[-1]),0)
            self.assertEqual(float(gprime[-1]),0)
