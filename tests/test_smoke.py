"""Comprehensive unit, integrity, and smoke tests for AMSD-Net repository.

Tests:
1. AMSDNet forward shape and deep supervision outputs.
2. Backward pass with DeepSupervisionLoss verifying MHCA gradient propagation.
3. Dataset center padding (608x608 for DRIVE, 704x704 for STARE) and random cropping (288x288).
4. Deterministic train/val split (80/20) with non-overlapping samples.
5. Metric evaluation with FOV masking.
6. Baseline models (FSGNet, UNet) forward pass.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import shutil
import tempfile
import unittest
import numpy as np
import torch
from PIL import Image

from src.models import build_model, AMSDNet, FSGNet, HAS_FSGNET, UNet
from src.losses import DiceTverskyLoss, DeepSupervisionLoss
from src.data.dataset import RetinalVesselDataset, center_pad_pil, resolve_data_dir
from src.engine.trainer import evaluate_metrics


class TestAMSDNetArchitecture(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3407)
        self.device = torch.device("cpu")

    def test_amsdnet_forward_deep_supervision(self):
        """Verify AMSDNet returns 3 multi-scale logits under deep supervision."""
        model = AMSDNet(
            in_channels=3,
            n_classes=1,
            base_c=32,  # use smaller base_c for fast test
            depths=[1, 1, 1, 1],
            kernel_size=7,
            attn_heads=4,
            attn_ds=2,
            grm_alpha=0.05,
            use_mhca=True,
            deep_supervision=True,
        ).to(self.device)
        # Training mode with deep_supervision=True returns 3 outputs
        model.train()
        dummy_x = torch.randn(2, 3, 288, 288, device=self.device)
        outputs = model(dummy_x)

        self.assertIsInstance(outputs, tuple)
        self.assertEqual(len(outputs), 3)
        out1, out2, out3 = outputs
        self.assertEqual(out1.shape, (2, 1, 288, 288))
        self.assertEqual(out2.shape, (2, 1, 288, 288))
        self.assertEqual(out3.shape, (2, 1, 288, 288))

        # Eval mode returns single primary head
        model.eval()
        with torch.no_grad():
            out_eval = model(dummy_x)
        self.assertIsInstance(out_eval, torch.Tensor)
        self.assertEqual(out_eval.shape, (2, 1, 288, 288))

    def test_amsdnet_forward_single_output(self):
        """Verify AMSDNet returns single logit tensor when deep_supervision=False."""
        model = AMSDNet(
            in_channels=3,
            n_classes=1,
            base_c=32,
            depths=[1, 1, 1, 1],
            attn_ds=2,
            use_mhca=True,
            deep_supervision=False,
        ).to(self.device)
        model.eval()

        dummy_x = torch.randn(1, 3, 288, 288, device=self.device)
        with torch.no_grad():
            out = model(dummy_x)

        self.assertIsInstance(out, torch.Tensor)
        self.assertEqual(out.shape, (1, 1, 288, 288))

    def test_amsdnet_backward_mhca_gradients(self):
        """Verify backward pass through DeepSupervisionLoss updates MHCA & GRM weights."""
        model = AMSDNet(
            in_channels=3,
            n_classes=1,
            base_c=32,
            depths=[1, 1, 1, 1],
            attn_ds=2,
            use_mhca=True,
            deep_supervision=True,
        ).to(self.device)
        model.train()

        base_loss = DiceTverskyLoss(bce_weight=0.5, tversky_weight=1.0)
        criterion = DeepSupervisionLoss(base_loss, weights=[1.0, 0.5, 0.25])

        x = torch.randn(2, 3, 288, 288, device=self.device, requires_grad=True)
        target = torch.randint(0, 2, (2, 1, 288, 288), device=self.device).float()

        outputs = model(x)
        loss = criterion(outputs, target)
        loss.backward()

        # Check gradients exist and are non-zero for MHCA modules
        for name, param in model.named_parameters():
            if "attn" in name and param.requires_grad:
                self.assertIsNotNone(param.grad, f"Gradient for {name} is None")
                self.assertGreater(param.grad.abs().sum().item(), 0.0, f"Gradient for {name} is zero")

        # Check gradients for GRM gating
        for name, param in model.named_parameters():
            if "gamma" in name and param.requires_grad:
                self.assertIsNotNone(param.grad, f"Gradient for {name} is None")


class TestBaselineModels(unittest.TestCase):
    @unittest.skipUnless(HAS_FSGNET and FSGNet is not None, "Optional third-party FSGNet excluded (see THIRD_PARTY_NOTICES.md)")
    def test_fsgnet_forward(self):
        model = FSGNet(in_channels=3, n_classes=1, base_c=16)
        x = torch.randn(1, 3, 128, 128)
        out1, out2, out3 = model(x)
        self.assertEqual(out1.shape, (1, 1, 128, 128))

    def test_unet_forward(self):
        model = UNet(in_channels=3, n_classes=1, base_c=16)
        x = torch.randn(1, 3, 128, 128)
        out = model(x)
        self.assertEqual(out.shape, (1, 1, 128, 128))


class TestDatasetAndPreprocessing(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        # Create a mock DRIVE dataset directory structure
        self.drive_dir = os.path.join(self.temp_dir, "DRIVE")
        train_img_dir = os.path.join(self.drive_dir, "training", "images")
        train_1st_dir = os.path.join(self.drive_dir, "training", "1st_manual")
        train_mask_dir = os.path.join(self.drive_dir, "training", "mask")
        test_img_dir = os.path.join(self.drive_dir, "test", "images")
        test_1st_dir = os.path.join(self.drive_dir, "test", "1st_manual")
        test_mask_dir = os.path.join(self.drive_dir, "test", "mask")

        for d in [train_img_dir, train_1st_dir, train_mask_dir, test_img_dir, test_1st_dir, test_mask_dir]:
            os.makedirs(d, exist_ok=True)

        # Generate 10 synthetic training images and 5 synthetic test images (DRIVE dimension: 565x584)
        for i in range(21, 31):
            img = Image.new("RGB", (565, 584), color=(i * 10, 100, 100))
            manual = Image.new("L", (565, 584), color=255 if i % 2 == 0 else 0)
            mask = Image.new("L", (565, 584), color=255)
            img.save(os.path.join(train_img_dir, f"{i}_training.tif"))
            manual.save(os.path.join(train_1st_dir, f"{i}_manual1.gif"))
            mask.save(os.path.join(train_mask_dir, f"{i}_training_mask.gif"))

        for i in range(1, 6):
            img = Image.new("RGB", (565, 584), color=(i * 20, 50, 50))
            manual = Image.new("L", (565, 584), color=255 if i % 2 == 0 else 0)
            mask = Image.new("L", (565, 584), color=255)
            img.save(os.path.join(test_img_dir, f"0{i}_test.tif"))
            manual.save(os.path.join(test_1st_dir, f"0{i}_manual1.gif"))
            mask.save(os.path.join(test_mask_dir, f"0{i}_test_mask.gif"))

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_center_pad(self):
        """Test center padding from 565x584 to 608x608."""
        raw = Image.new("RGB", (565, 584), color=(128, 128, 128))
        padded = center_pad_pil(raw, (608, 608), fill=0)
        self.assertEqual(padded.size, (608, 608))

    def test_deterministic_split(self):
        """Verify train/val split is strictly 80/20 and disjoint."""
        train_ds = RetinalVesselDataset(
            root=self.drive_dir, dataset_name="DRIVE", split="train", val_ratio=0.2, seed=3407
        )
        val_ds = RetinalVesselDataset(
            root=self.drive_dir, dataset_name="DRIVE", split="val", val_ratio=0.2, seed=3407
        )
        test_ds = RetinalVesselDataset(
            root=self.drive_dir, dataset_name="DRIVE", split="test"
        )

        self.assertEqual(len(train_ds), 8)  # 80% of 10
        self.assertEqual(len(val_ds), 2)    # 20% of 10
        self.assertEqual(len(test_ds), 5)   # 5 test samples

        # Confirm train and val stem sets are completely disjoint
        train_stems = {s["stem"] for s in train_ds.samples}
        val_stems = {s["stem"] for s in val_ds.samples}
        self.assertTrue(train_stems.isdisjoint(val_stems))

    def test_train_crop_and_eval_full_pad(self):
        """Check train produces crop 288x288, eval produces padded 608x608."""
        train_ds = RetinalVesselDataset(
            root=self.drive_dir, dataset_name="DRIVE", split="train", crop_size=288, input_size=(608, 608)
        )
        test_ds = RetinalVesselDataset(
            root=self.drive_dir, dataset_name="DRIVE", split="test", crop_size=288, input_size=(608, 608)
        )

        b_tr = train_ds[0]
        self.assertEqual(b_tr["image"].shape, (3, 288, 288))
        self.assertEqual(b_tr["label"].shape, (1, 288, 288))
        self.assertEqual(b_tr["fov"].shape, (1, 288, 288))

        b_te = test_ds[0]
        self.assertEqual(b_te["image"].shape, (3, 608, 608))
        self.assertEqual(b_te["label"].shape, (1, 608, 608))
        self.assertEqual(b_te["fov"].shape, (1, 608, 608))


class TestMetricEvaluation(unittest.TestCase):
    def test_fov_masked_metrics(self):
        """Verify metric calculation inside FOV mask."""
        # Create perfect prediction inside FOV, wrong outside FOV
        fov = np.zeros((100, 100), dtype=bool)
        fov[20:80, 20:80] = True

        gt = np.zeros((100, 100), dtype=np.uint8)
        gt[30:70, 30:70] = 1

        pred = np.zeros((100, 100), dtype=float)
        pred[30:70, 30:70] = 0.95  # perfect TP inside FOV
        pred[0:10, 0:10] = 0.99    # outside FOV false positives (should be ignored)

        metrics = evaluate_metrics(y_true=gt, y_prob=pred, threshold=0.5, fov=fov)
        self.assertAlmostEqual(metrics["dice"], 1.0, places=3)
        self.assertAlmostEqual(metrics["iou"], 1.0, places=3)
        self.assertAlmostEqual(metrics["acc"], 1.0, places=3)
        self.assertAlmostEqual(metrics["sen"], 1.0, places=3)
        self.assertAlmostEqual(metrics["spe"], 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
