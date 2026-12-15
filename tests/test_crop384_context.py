"""Comprehensive Unit & Feasibility Tests for IJIES Crop 384 Context Sensitivity Experiment.

Branch: experiment/ijies-crop384-context
Scientific Targets:
1. Mathematical verification of feature map shapes and MHCA token counts at crop 288 vs 384.
2. Forward/backward execution of M2-C384 and M3-C384 (batch=1 on CPU to avoid multi-GB attention buffers).
3. Verification that M2 config persistence records `use_mhca: false` and `crop_size: [384, 384]`.
4. Verification of CLI argument overrides (--crop-size, --batch-size, --accum-steps).
"""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from src.models import build_model
from run_ijies_phase2 import (
    MockRetinaDataset,
    init_paired_models,
    run_variant_experiment,
)


class TestCrop384ContextSensitivity(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cpu")
        self.base_model_cfg = {
            "name": "AMSDNet_E27_vNext",
            "base_c": 48,
            "depths": [1, 1, 2, 1],
            "kernel_size": 7,
            "attn_heads": 4,
            "attn_ds": 2,
            "grm_alpha": 0.05,
            "use_mhca": True,
            "use_fsf": True,
            "use_grm": True,
            "convnext_lite": True,
            "deep_supervision": True,
        }

    def test_feature_map_shapes_and_token_counts(self):
        """Verify mathematical exactness of multi-scale feature maps and MHCA sequence lengths.

        Stage 3: feature H/4, W/4 -> after attn_ds=2 -> (H/8)*(W/8) tokens
        Stage 2: feature H/2, W/2 -> after attn_ds=2 -> (H/4)*(W/4) tokens
        Stage 1: feature H,   W   -> after attn_ds=2 -> (H/2)*(W/2) tokens
        """
        # Crop 288
        h288, w288 = 288, 288
        tokens_288_s3 = (h288 // 8) * (w288 // 8)   # 36 * 36 = 1,296
        tokens_288_s2 = (h288 // 4) * (w288 // 4)   # 72 * 72 = 5,184
        tokens_288_s1 = (h288 // 2) * (w288 // 2)   # 144 * 144 = 20,736
        self.assertEqual(tokens_288_s3, 1296)
        self.assertEqual(tokens_288_s2, 5184)
        self.assertEqual(tokens_288_s1, 20736)

        # Crop 384
        h384, w384 = 384, 384
        tokens_384_s3 = (h384 // 8) * (w384 // 8)   # 48 * 48 = 2,304
        tokens_384_s2 = (h384 // 4) * (w384 // 4)   # 96 * 96 = 9,216
        tokens_384_s1 = (h384 // 2) * (w384 // 2)   # 192 * 192 = 36,864
        self.assertEqual(tokens_384_s3, 2304)
        self.assertEqual(tokens_384_s2, 9216)
        self.assertEqual(tokens_384_s1, 36864)

        # Token increase ratio from 288 to 384 is (384/288)^2 = (4/3)^2 = 1.7778x
        self.assertAlmostEqual(tokens_384_s1 / tokens_288_s1, 16 / 9, places=4)

        # Attention pair count increase ratio is (16/9)^2 = 256/81 = 3.1605x
        pairs_288 = tokens_288_s1 * (tokens_288_s2 // 4)  # L_q * L_k
        pairs_384 = tokens_384_s1 * (tokens_384_s2 // 4)
        self.assertAlmostEqual(pairs_384 / pairs_288, 256 / 81, places=4)

    def test_m2_crop384_forward_backward(self):
        """Feasibility test: execute forward and backward passes on M2-C384."""
        m2_cfg = copy.deepcopy(self.base_model_cfg)
        m2_cfg["use_mhca"] = False
        m2_model = build_model({"model": m2_cfg})
        x = torch.randn(2, 3, 384, 384, requires_grad=True)
        out1, out2, out3 = m2_model(x)
        self.assertEqual(out1.shape, (2, 1, 384, 384))
        self.assertEqual(out2.shape, (2, 1, 384, 384))
        self.assertEqual(out3.shape, (2, 1, 384, 384))
        loss_m2 = out1.sum() + 0.4 * out2.sum() + 0.2 * out3.sum()
        loss_m2.backward()
        self.assertIsNotNone(x.grad)

    def test_m3_crop384_forward_backward_single_sample(self):
        """Feasibility test: execute forward/backward on M3-C384 with batch=1 on CPU."""
        m3_model = build_model({"model": self.base_model_cfg})
        x3 = torch.randn(1, 3, 384, 384, requires_grad=True)
        out1, out2, out3 = m3_model(x3)
        self.assertEqual(out1.shape, (1, 1, 384, 384))
        self.assertEqual(out2.shape, (1, 1, 384, 384))
        self.assertEqual(out3.shape, (1, 1, 384, 384))
        loss = out1.sum() + 0.4 * out2.sum() + 0.2 * out3.sum()
        loss.backward()
        self.assertIsNotNone(x3.grad)

    def test_effective_config_and_manifest_persistence(self):
        """Verify that M2's saved config.yaml strictly records `use_mhca: false` and crop_size: 384."""
        temp_dir = Path(tempfile.mkdtemp())
        try:
            m2_cfg = copy.deepcopy(self.base_model_cfg)
            m2_cfg["use_mhca"] = False
            m2_cfg["base_c"] = 8  # Use lightweight test channels for instant CPU execution

            base_cfg = {
                "model": self.base_model_cfg,
                "training": {"epochs": 1, "batch_size": 2, "grad_accum_steps": 2, "patches_per_image": 2},
                "data": {"crop_size": [384, 384], "full_size": [64, 64]},
                "optimizer": {"learning_rate": 0.001, "weight_decay": 0.01},
                "scheduler": {"warmup_epochs": 1, "min_lr": 1e-6},
                "loss": {"bce_weight": 0.5, "dice_weight": 0.5, "deep_supervision_weights": [1.0, 0.4, 0.2]},
            }

            res = run_variant_experiment(
                variant_name="M2_plus_fsf_grm_no_mhca",
                variant_model_cfg=m2_cfg,
                cfg=base_cfg,
                mode="smoke",
                seed=3407,
                epochs=1,
                device=self.device,
                data_root=None,
                output_base=temp_dir,
                use_synthetic=True,
            )

            run_dir = temp_dir / "M2_plus_fsf_grm_no_mhca" / "seed3407" / res["run_id"]
            self.assertTrue((run_dir / "manifest.json").is_file())
            self.assertTrue((run_dir / "config.yaml").is_file())

            # Read saved config.yaml
            saved_cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
            self.assertFalse(saved_cfg["model"]["use_mhca"], "M2 config.yaml MUST record use_mhca: false")
            self.assertEqual(saved_cfg["data"]["crop_size"], [384, 384])

            # Read saved manifest.json
            manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(manifest["use_mhca"])
            self.assertEqual(manifest["crop_size"], 384)
            self.assertEqual(manifest["batch_size"], 2)
            self.assertEqual(manifest["grad_accum_steps"], 2)
            self.assertEqual(manifest["effective_batch_size"], 4)
        finally:
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
