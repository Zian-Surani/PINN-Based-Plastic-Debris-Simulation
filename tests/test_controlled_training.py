import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from config import all_experiments
from core.training import build_dataset,physics_losses
from core.pinn_model import PINN
from core.controlled_training import build_labels,basic_physics,train,refine
from core.training import train_checkpoint,refine_checkpoint

class ControlledTrainingTests(unittest.TestCase):
    def test_matched_upwind_optimizer_path_matches_legacy(self):
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);old=folder/'old.pt';new=folder/'new.pt'
            train_checkpoint(old,seed=73,iterations=3)
            train(new,seed=73,iterations=3)
            for stage,a,b in [('adam',old,new)]:
                aa=torch.load(a,weights_only=True)['state_dict'];bb=torch.load(b,weights_only=True)['state_dict']
                for key in aa:torch.testing.assert_close(aa[key],bb[key],rtol=0,atol=0,msg=stage+key)
            oa=folder/'old_final.pt';nb=folder/'new_final.pt'
            refine_checkpoint(old,oa,max_iter=2,mass_snapshot_weight=20)
            refine(new,nb,budget=2,mass_weight=20)
            aa=torch.load(oa,weights_only=True)['state_dict'];bb=torch.load(nb,weights_only=True)['state_dict']
            for key in aa:torch.testing.assert_close(aa[key],bb[key],rtol=0,atol=0,msg=key)

    def test_upwind_cache_reproduces_original_labels(self):
        x,y,_=build_labels('upwind')
        original_x,original_y=build_dataset(all_experiments())
        np.testing.assert_array_equal(x,original_x)
        np.testing.assert_array_equal(y,original_y)

    def test_basic_physics_matches_original_nonintegral_terms(self):
        torch.set_num_threads(2);torch.manual_seed(9);model=PINN()
        z=torch.rand(20,6);z[:,3:]=torch.tensor(all_experiments()[0].coefficients)
        ic=z.clone();ic[:,2]=0;bc=z.clone();bc[:10,0]=0;bc[10:,0]=1
        quad=z[:1].repeat(1024,1)
        original=physics_losses(model,z,ic,bc,quad);basic=basic_physics(model,z,ic,bc)
        for a,b in zip(original[:3],basic[:3]):torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_label_free_never_reads_numerical_supervision(self):
        with tempfile.TemporaryDirectory() as folder,patch('core.controlled_training.build_labels',side_effect=AssertionError('Numerical labels requested')):
            source=Path(folder)/'adam.pt';target=Path(folder)/'final.pt'
            meta=train(source,seed=71,teacher='none',iterations=2,label_free=True)
            result=refine(source,target,mass_weight=0,budget=1)
            self.assertEqual(meta['weights']['data'],0)
            self.assertEqual(meta['weights']['mass'],0)
            self.assertIsNone(meta['label_cache_sha256'])
            self.assertEqual(result['refinement']['fixed_counts']['data'],0)
            self.assertEqual(result['refinement']['fixed_counts']['mass_quadrature'],0)

if __name__=='__main__':unittest.main()
