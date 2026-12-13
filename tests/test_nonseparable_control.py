import unittest
import tempfile
from pathlib import Path
import torch
from scripts.nonseparable_control import physics,DELTA
from core.pinn_inference import load_pinn

class NonseparableControlTests(unittest.TestCase):
    def test_shear_residual_has_correct_velocity_and_diffusion(self):
        class Polynomial(torch.nn.Module):
            def forward(self,z):return z[:,0:1]**2+z[:,1:2]**2+z[:,2:3]
        z=torch.tensor([[.2,.3,.4,.7,.02,.05],[.6,.4,.2,.9,.03,.04]],dtype=torch.float32)
        ic=z.clone();ic[:,2]=0;bc=z.clone();bc[:,0]=torch.tensor([0.,1.])
        measured=physics(Polynomial(),z,ic,bc)[0]
        expected=(1+2*z[:,0]*z[:,3]*(1+DELTA*torch.cos(2*torch.pi*z[:,1]))-2*z[:,4]-2*z[:,5]).square().mean()
        torch.testing.assert_close(measured,expected)
    def test_production_loader_rejects_shear_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'shear.pt';torch.save({'metadata':{'schema':'nonseparable_shear_v1'},'state_dict':{}},path)
            with self.assertRaises(ValueError):load_pinn(path)

if __name__=='__main__':unittest.main()
