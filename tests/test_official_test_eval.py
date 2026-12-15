"""Unit tests for the official test set unsealing and evaluation pipeline.

Verifies:
1. Architecture instantiation contract for M2, M3, and FSG-Net.
2. Clinical error overlay generation (TP green, FP red, FN blue).
3. Metric aggregation and strict threshold locking.
4. Publication-ready LaTeX table formatting.
"""

from __future__ import annotations

import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.models import HAS_FSGNET
from scripts.evaluate_official_test_set import (
    build_model_by_variant,
    create_error_overlay,
    evaluate_official_test_set,
    generate_publication_latex_table,
    VARIANT_DISPLAY_NAMES,
)


class MockTestDataset(Dataset):
    """Synthetic dataset simulating 2 official DRIVE test samples."""

    def __init__(self, count: int = 2, size: int = 64):
        self.count = count
        self.size = size

    def __len__(self):
        return self.count

    def __getitem__(self, idx):
        # 3-channel normalized image
        img = torch.randn(3, self.size, self.size, dtype=torch.float32)
        # Binary vessel mask
        lbl = torch.zeros(1, self.size, self.size, dtype=torch.float32)
        lbl[0, 10:20, 10:20] = 1.0
        # Binary FOV mask
        fov = torch.ones(1, self.size, self.size, dtype=torch.bool)
        return {
            "image": img,
            "label": lbl,
            "fov": fov,
            "id": f"test_{idx+1:02d}",
        }


class DummyModel(nn.Module):
    """Dummy model returning predictable logits."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 1, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class TestOfficialTestSetEvaluation(unittest.TestCase):

    def test_model_instantiation(self):
        """Verifies that all 3 variants instantiate with correct parameter profiles."""
        m2 = build_model_by_variant("M2_plus_fsf_grm_no_mhca")
        p_m2 = sum(p.numel() for p in m2.parameters())
        self.assertEqual(p_m2, 10619382, f"M2 should have 10,619,382 parameters, got {p_m2}")

        m3 = build_model_by_variant("M3_full_e27_vnext")
        p_m3 = sum(p.numel() for p in m3.parameters())
        self.assertEqual(p_m3, 12171702, f"M3 should have 12,171,702 parameters, got {p_m3}")

        if HAS_FSGNET:
            fsg = build_model_by_variant("fsgnet_official")
            p_fsg = sum(p.numel() for p in fsg.parameters())
            self.assertEqual(p_fsg, 16852527, f"FSG-Net should have 16,852,527 parameters, got {p_fsg}")
        else:
            with self.assertRaises(ImportError):
                build_model_by_variant("fsgnet_official")

    def test_create_error_overlay(self):
        """Verifies that the clinical error overlay correctly applies RGB colors."""
        h, w = 32, 32
        img_rgb = np.full((h, w, 3), 100, dtype=np.uint8)
        gt = np.zeros((h, w), dtype=np.float32)
        pred = np.zeros((h, w), dtype=np.float32)
        fov = np.ones((h, w), dtype=np.float32)

        # Region 1: True Positive (TP) -> (10, 10)
        gt[10, 10] = 1.0
        pred[10, 10] = 1.0

        # Region 2: False Positive (FP) -> (15, 15)
        gt[15, 15] = 0.0
        pred[15, 15] = 1.0

        # Region 3: False Negative (FN) -> (20, 20)
        gt[20, 20] = 1.0
        pred[20, 20] = 0.0

        overlay_pil = create_error_overlay(img_rgb, gt, pred, fov)
        arr = np.array(overlay_pil)

        self.assertEqual(arr.shape, (h, w, 3))
        # TP should be Green [30, 220, 80]
        self.assertEqual(list(arr[10, 10]), [30, 220, 80])
        # FP should be Red [235, 40, 40]
        self.assertEqual(list(arr[15, 15]), [235, 40, 40])
        # FN should be Blue [40, 160, 245]
        self.assertEqual(list(arr[20, 20]), [40, 160, 245])

    def test_evaluate_official_test_set_mock(self):
        """Verifies single-pass mock evaluation across synthetic test samples."""
        ds = MockTestDataset(count=2, size=32)
        loader = DataLoader(ds, batch_size=1, shuffle=False)
        model = DummyModel()
        device = torch.device("cpu")

        agg_tau, agg_05, sample_recs = evaluate_official_test_set(
            model=model,
            test_loader=loader,
            device=device,
            tau_star=0.60,
            save_dir=None,
            save_visuals=False,
        )

        self.assertEqual(len(sample_recs), 2)
        self.assertIn("f1", agg_tau)
        self.assertIn("iou", agg_tau)
        self.assertIn("accuracy", agg_tau)
        self.assertIn("cldice", agg_tau)
        self.assertIn("auc_roc", agg_tau)

    def test_latex_table_generation(self):
        """Verifies publication LaTeX table structure and formatting."""
        data = [
            {
                "Architecture": "AMSD-Net (Proposed M2)",
                "Params_M": 10.62,
                "Latency_ms": 159.8,
                "F1_mean": 0.7675,
                "F1_std": 0.0053,
                "IoU_mean": 0.6234,
                "IoU_std": 0.0068,
                "Acc_mean": 0.9542,
                "Acc_std": 0.0021,
                "Sen_mean": 0.7712,
                "Sen_std": 0.0112,
                "Spe_mean": 0.9780,
                "Spe_std": 0.0034,
                "clDice_mean": 0.8123,
                "clDice_std": 0.0089,
            },
            {
                "Architecture": "FSG-Net (Official Baseline)",
                "Params_M": 16.85,
                "Latency_ms": 230.7,
                "F1_mean": 0.7702,
                "F1_std": 0.0041,
                "IoU_mean": 0.6268,
                "IoU_std": 0.0054,
                "Acc_mean": 0.9550,
                "Acc_std": 0.0019,
                "Sen_mean": 0.7785,
                "Sen_std": 0.0098,
                "Spe_mean": 0.9775,
                "Spe_std": 0.0031,
                "clDice_mean": 0.8145,
                "clDice_std": 0.0076,
            },
        ]
        df = pd.DataFrame(data)
        tex = generate_publication_latex_table(df)

        self.assertIn(r"\begin{table*}[t]", tex)
        self.assertIn(r"\end{table*}", tex)
        self.assertIn(r"\textbf{AMSD-Net (Proposed M2)}", tex)
        self.assertIn("10.62", tex)
        self.assertIn("159.8", tex)
        self.assertIn("0.7675", tex)


if __name__ == "__main__":
    unittest.main()
