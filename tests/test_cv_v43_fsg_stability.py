"""Tests v4.3 without using DRIVE official test data or remote checkpoints."""
import copy
import math
import unittest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.cv.stable_fsg import (
    UpstreamFSGStableLogits,
    expose_upstream_logits,
    HEADS,
    HAS_UPSTREAM_VENDOR,
    UPSTREAM_NORMALIZED_SHA256,
    EXPECTED_UPSTREAM_NORMALIZED_SHA256,
)
if HAS_UPSTREAM_VENDOR:
    from src.vendor.FSGNet_OFFICIAL_UNMODIFIED import FSGNet
else:
    FSGNet = None
from src.engine.numerical_diagnostics import train_one_epoch_checked
from src.losses import DiceTverskyLoss, DeepSupervisionLoss


class MiniDS(Dataset):
    def __len__(self): return 4
    def __getitem__(self, i):
        torch.manual_seed(i + 14)
        x = torch.randn(3, 16, 16)
        return {'image':x, 'label':(x[0:1] > 0).float()}


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__(); self.conv=nn.Conv2d(3,1,3,padding=1)
    def forward(self,x):return (self.conv(x),)


class BadModel(nn.Module):
    def __init__(self): super().__init__(); self.w=nn.Parameter(torch.zeros(()))
    def forward(self,x):
        return (torch.zeros(x.size(0),1,*x.shape[-2:],device=x.device)+self.w*float('nan'),)


class TestV43(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @unittest.skipUnless(HAS_UPSTREAM_VENDOR and FSGNet is not None, "Optional third-party upstream FSGNet not fetched (run scripts/setup_upstream_fsgnet.py)")
    def test_official_vendor_source_fingerprint(self):
        self.assertEqual(UPSTREAM_NORMALIZED_SHA256,EXPECTED_UPSTREAM_NORMALIZED_SHA256)

    @unittest.skipUnless(HAS_UPSTREAM_VENDOR and FSGNet is not None, "Optional third-party upstream FSGNet not fetched (run scripts/setup_upstream_fsgnet.py)")
    def test_exact_pre_sigmoid_output_and_same_state_dict(self):
        torch.manual_seed(11)
        upstream=FSGNet(channel=3,n_classes=1,base_c=4,depths=(0,0,0,0),kernel_size=3).eval()
        stable=UpstreamFSGStableLogits(base_c=4,depths=(0,0,0,0),kernel_size=3).eval()
        stable.backbone.load_state_dict(upstream.state_dict(),strict=True)
        self.assertEqual(list(upstream.state_dict()),list(stable.backbone.state_dict()))
        for head in HEADS:
            self.assertIsInstance(getattr(upstream,head)[-1],nn.Sigmoid)
            self.assertIsInstance(getattr(stable.backbone,head)[-1],nn.Identity)
        x=torch.randn(1,3,64,64)
        with torch.no_grad():
            out_up=upstream(x); out_stable=stable(x)
        for prob,logit in zip(out_up,out_stable):
            self.assertTrue(torch.allclose(prob,torch.sigmoid(logit),atol=1e-6,rtol=1e-5))

    def test_sigmoid_saturation_does_not_destroy_raw_logits(self):
        head=nn.Sequential(nn.Conv2d(1,1,1,bias=True),nn.Sigmoid())
        with torch.no_grad():
            head[0].weight.fill_(0);head[0].bias.fill_(11.)
        head=expose_single_test(head)
        out=head(torch.zeros(1,1,2,2))
        self.assertTrue(torch.allclose(out,torch.full_like(out,11.)))
        self.assertTrue(torch.isfinite(out).all().item())

    def test_train_updates_no_skips(self):
        model=SimpleModel(); loader=DataLoader(MiniDS(),batch_size=1)
        optim=torch.optim.AdamW(model.parameters(),lr=1e-3)
        crit=DeepSupervisionLoss(DiceTverskyLoss(),weights=[1,0,0])
        events=[]
        loss,updates=train_one_epoch_checked(model,loader,optim,crit,torch.device('cpu'),accum_steps=2,epoch=1,
            after_optimizer_step=lambda ok: events.append(ok))
        self.assertTrue(math.isfinite(loss));self.assertEqual(updates,2);self.assertEqual(events,[True,True])

    def test_fails_fast_on_nonfinite_loss(self):
        model=BadModel();loader=DataLoader(MiniDS(),batch_size=2)
        optim=torch.optim.SGD(model.parameters(),lr=0.1)
        crit=DeepSupervisionLoss(DiceTverskyLoss(),weights=[1,0,0])
        with self.assertRaisesRegex(FloatingPointError,'Nonfinite'):
            train_one_epoch_checked(model,loader,optim,crit,torch.device('cpu'),epoch=1)

    def test_cli_strictly_avoids_outer_for_diagnostics(self):
        from pathlib import Path
        txt=Path('run_cv_v43.py').read_text()
        self.assertIn("if args.smoke or args.diagnostic:",txt)
        self.assertIn("'outer_evaluated_once':False",txt)
        self.assertIn("if completed != planned",txt)


def expose_single_test(head):
    # Same parameter-free conversion required by the stable adapter.
    from src.cv.stable_fsg import expose_upstream_logits
    wrapper = nn.Module()
    for name in HEADS:
        setattr(wrapper,name,head if name=='output_layer1' else copy.deepcopy(head))
    expose_upstream_logits(wrapper)
    return wrapper.output_layer1

if __name__=='__main__':unittest.main()
