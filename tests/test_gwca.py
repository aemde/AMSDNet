"""Small, dataset-free tests. Run with: python -m unittest tests/test_gwca.py"""
import unittest
import torch
from src.models import AMSDNet, build_model
from src.models.modules.gated_window_cross_attention import GatedWindowCrossAttention2D

class TestGWCA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(min(2, torch.get_num_threads()))

    def test_nondivisible_windows_and_mask(self):
        torch.manual_seed(7)
        att=GatedWindowCrossAttention2D(16,8,heads=4,window_size=8)
        result=att(torch.randn(1,8,9,11),torch.randn(1,16,17,21))
        self.assertEqual(tuple(result.shape),(1,16,17,21))
        self.assertTrue(torch.isfinite(result).all())
        result.square().mean().backward()
        self.assertIsNotNone(att.q_proj.weight.grad)
        self.assertGreater(att.q_proj.weight.grad.abs().sum().item(),0)

    def test_identity_path_when_gamma_zero(self):
        att=GatedWindowCrossAttention2D(16,16,heads=4,window_size=8,gamma_init=0)
        decoder=torch.randn(1,16,7,8)
        skip=torch.randn(1,16,9,15)
        out=att(decoder,skip)
        self.assertTrue(torch.equal(out,skip))

    def test_config_model_three_heads_and_backward(self):
        model=AMSDNet(base_c=8,depths=(1,1,1,1),attn_heads=4,
                      attention_mode='gwca',gwca_stages=(3,),gwca_window_size=8)
        self.assertEqual(sum(isinstance(v,GatedWindowCrossAttention2D) for v in model.modules()),1)
        self.assertIsNone(model.grm3.ca)
        x=torch.randn(1,3,64,64)
        model.train();outs=model(x)
        self.assertEqual(len(outs),3)
        self.assertEqual(tuple(outs[0].shape),(1,1,64,64))
        sum(o.square().mean() for o in outs).backward()
        self.assertGreater(model.gwca3.gamma.grad.abs().sum().item(),0)
        model.eval()
        with torch.no_grad():self.assertEqual(tuple(model(x).shape),(1,1,64,64))

    def test_legacy_default_remains_active(self):
        model=AMSDNet(base_c=8,depths=(1,1,1,1),attn_heads=4,use_mhca=True)
        self.assertEqual(model.attention_mode,'legacy')
        self.assertIsNotNone(model.grm3.ca)
        self.assertIsNone(model.gwca3)

    def test_control_is_attention_free(self):
        model=AMSDNet(base_c=8,depths=(1,1,1,1),attn_heads=4,attention_mode='none')
        self.assertIsNone(model.grm3.ca)
        self.assertIsNone(model.gwca3)

    def test_bad_stage_is_rejected(self):
        with self.assertRaises(ValueError):
            AMSDNet(base_c=8,attention_mode='gwca',gwca_stages=[4])

if __name__=='__main__':unittest.main()
