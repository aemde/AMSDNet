import unittest
import torch
import torch.nn as nn
from src.models.amsdnet import AMSDNet, AMSDNet_E27_vNext
from src.models import build_model


class TestE27vNextAblation(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_full_vnext_forward_backward_params(self):
        """Full Candidate B: 12,171,702 params, 100% active, zero dead weights."""
        model = AMSDNet_E27_vNext(
            in_channels=3,
            n_classes=1,
            base_c=48,
            depths=(1, 1, 2, 1),
            kernel_size=7,
            attn_heads=4,
            attn_ds=2,
            grm_alpha=0.05,
            use_mhca=True,
            use_fsf=True,
            use_grm=True,
            convnext_lite=True,
            deep_supervision=True,
        )

        total_params = sum(p.numel() for p in model.parameters())
        self.assertEqual(total_params, 12_171_702)

        # Train mode forward: returns 3 deep supervision heads
        model.train()
        x = torch.randn(1, 3, 64, 64, requires_grad=True)
        out = model(x)
        self.assertIsInstance(out, tuple)
        self.assertEqual(len(out), 3)
        self.assertEqual(out[0].shape, (1, 1, 64, 64))
        self.assertEqual(out[1].shape, (1, 1, 64, 64))
        self.assertEqual(out[2].shape, (1, 1, 64, 64))

        # Backward pass: all parameters must receive gradients
        loss = sum(o.sum() for o in out)
        loss.backward()

        dead_params = [name for name, p in model.named_parameters() if p.grad is None]
        self.assertEqual(dead_params, [], f"Found dead parameters in full vNext: {dead_params}")

        # Eval mode forward: returns primary head only
        model.eval()
        with torch.no_grad():
            out_eval = model(x)
            self.assertIsInstance(out_eval, torch.Tensor)
            self.assertEqual(out_eval.shape, (1, 1, 64, 64))

    def test_ablation_no_mhca(self):
        """Ablation 1 (A0): use_mhca=False disables internal cross-attention inside GRM."""
        model = AMSDNet(
            base_c=48,
            use_mhca=False,
            use_fsf=True,
            use_grm=True,
            convnext_lite=True,
            deep_supervision=True,
        )
        total_params = sum(p.numel() for p in model.parameters())
        # Exactly matches previously audited A0 parameter count
        self.assertEqual(total_params, 10_619_382)

        model.train()
        x = torch.randn(1, 3, 64, 64, requires_grad=True)
        out = model(x)
        loss = sum(o.sum() for o in out)
        loss.backward()

        dead_params = [name for name, p in model.named_parameters() if p.grad is None]
        self.assertEqual(dead_params, [], f"Found dead parameters when use_mhca=False: {dead_params}")

    def test_ablation_no_grm(self):
        """Ablation 2: use_grm=False completely bypasses GRM-Lite (identity pass-through)."""
        model = AMSDNet(
            base_c=48,
            use_mhca=False,
            use_fsf=True,
            use_grm=False,
            convnext_lite=True,
            deep_supervision=True,
        )
        total_params = sum(p.numel() for p in model.parameters())
        # GRM is removed, saving ca, gate, local_residual, and out_norm
        self.assertLess(total_params, 10_619_382)

        model.train()
        x = torch.randn(1, 3, 64, 64, requires_grad=True)
        out = model(x)
        loss = sum(o.sum() for o in out)
        loss.backward()

        dead_params = [name for name, p in model.named_parameters() if p.grad is None]
        self.assertEqual(dead_params, [], f"Found dead parameters when use_grm=False: {dead_params}")

    def test_ablation_no_fsf(self):
        """Ablation 3: use_fsf=False switches to Standard 2-scale Skip Fusion."""
        model = AMSDNet(
            base_c=48,
            use_mhca=True,
            use_fsf=False,
            use_grm=True,
            convnext_lite=True,
            deep_supervision=True,
        )
        self.assertIsNone(model.low1)
        total_params = sum(p.numel() for p in model.parameters())
        self.assertLess(total_params, 12_171_702)

        model.train()
        x = torch.randn(1, 3, 64, 64, requires_grad=True)
        out = model(x)
        loss = sum(o.sum() for o in out)
        loss.backward()

        dead_params = [name for name, p in model.named_parameters() if p.grad is None]
        self.assertEqual(dead_params, [], f"Found dead parameters when use_fsf=False: {dead_params}")

    def test_ablation_backbone_only(self):
        """Ablation 4 (M0): Baseline encoder + standard skip decoder (no FSF, no GRM)."""
        model = AMSDNet(
            base_c=48,
            use_mhca=False,
            use_fsf=False,
            use_grm=False,
            convnext_lite=True,
            deep_supervision=True,
        )
        total_params = sum(p.numel() for p in model.parameters())
        self.assertLess(total_params, 10_000_000)

        model.train()
        x = torch.randn(1, 3, 64, 64, requires_grad=True)
        out = model(x)
        loss = sum(o.sum() for o in out)
        loss.backward()

        dead_params = [name for name, p in model.named_parameters() if p.grad is None]
        self.assertEqual(dead_params, [], f"Found dead parameters in M0 backbone: {dead_params}")

    def test_ablation_no_convnext(self):
        """Ablation 5: convnext_lite=False replaces ConvNeXt blocks with standard 3x3 ConvBNAct."""
        model = AMSDNet(
            base_c=48,
            use_mhca=True,
            use_fsf=True,
            use_grm=True,
            convnext_lite=False,
            deep_supervision=True,
        )
        total_params = sum(p.numel() for p in model.parameters())
        self.assertNotEqual(total_params, 12_171_702)

        model.train()
        x = torch.randn(1, 3, 64, 64, requires_grad=True)
        out = model(x)
        loss = sum(o.sum() for o in out)
        loss.backward()

        dead_params = [name for name, p in model.named_parameters() if p.grad is None]
        self.assertEqual(dead_params, [])

    def test_ablation_no_deep_supervision(self):
        """Ablation 6: deep_supervision=False omits head2 and head3."""
        model = AMSDNet(
            base_c=48,
            use_mhca=True,
            use_fsf=True,
            use_grm=True,
            convnext_lite=True,
            deep_supervision=False,
        )
        self.assertIsNone(model.head3)
        self.assertIsNone(model.head2)

        # Even in train mode, returns single tensor
        model.train()
        x = torch.randn(1, 3, 64, 64, requires_grad=True)
        out = model(x)
        self.assertIsInstance(out, torch.Tensor)
        self.assertEqual(out.shape, (1, 1, 64, 64))

        loss = out.sum()
        loss.backward()
        dead_params = [name for name, p in model.named_parameters() if p.grad is None]
        self.assertEqual(dead_params, [])

    def test_build_model_integration(self):
        """Verifies build_model instantiates AMSDNet with custom ablation configs."""
        cfg = {
            "model": {
                "name": "AMSDNet_E27_vNext",
                "base_c": 48,
                "use_mhca": False,
                "use_fsf": True,
                "use_grm": True,
                "convnext_lite": True,
                "deep_supervision": True,
            }
        }
        model = build_model(cfg)
        self.assertIsInstance(model, AMSDNet)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 10_619_382)


if __name__ == "__main__":
    unittest.main()
