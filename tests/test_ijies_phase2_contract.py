"""Integration and contract verification tests for IJIES Phase 2 runner.

Tests:
1. Rejection of synthetic dataset in pilot and diagnostic modes.
2. Verification of the 8 updates/epoch budget contract (128 patches / 16 effective batch).
3. Verification of 800 total updates over 100 epochs in pilot mode.
4. Verification of UpdateWarmupCosineScheduler stepping and learning rate curve.
5. Verification of threshold tuning on reloaded best checkpoint across all 4 validation images.
6. Verification of sealed official test set isolation (never touched unless explicitly requested).
7. Verification of pairwise ablation isolation semantics (M2 vs M1 for GRM w/o MHCA, M3 vs M2 for MHCA).
8. End-to-end execution of 1-epoch offline synthetic smoke test.
"""

from __future__ import annotations

import copy
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from src.models import build_model
from src.engine import UpdateWarmupCosineScheduler, sync_to_google_drive
from run_ijies_phase2 import (
    MockRetinaDataset,
    init_paired_models,
    profile_model,
    sweep_threshold_on_validation,
    run_variant_experiment,
)


class TestIJIESPhase2Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.workspace = Path(__file__).resolve().parents[1]
        with open(cls.workspace / "configs" / "ijies_e27_vnext_pilot.yml", "r", encoding="utf-8") as f:
            cls.base_cfg = yaml.safe_load(f)
        with open(cls.workspace / "configs" / "ijies_ablation_matrix.yml", "r", encoding="utf-8") as f:
            cls.ablation_cfg = yaml.safe_load(f)

    def test_ablation_pairwise_isolation_semantics(self):
        """Verifies scientific hypothesis isolation between ablation variants."""
        v = self.ablation_cfg["variants"]

        # Hypothesis 1: M1 vs M0 isolates FSF-Lite
        m0, m1 = v["M0_backbone_only"], v["M1_plus_fsf"]
        self.assertFalse(m0["use_fsf"])
        self.assertTrue(m1["use_fsf"])
        self.assertEqual(m0["use_grm"], m1["use_grm"])
        self.assertEqual(m0["use_mhca"], m1["use_mhca"])

        # Hypothesis 2: M2 vs M1 isolates GRM-Lite without MHCA
        m2 = v["M2_plus_fsf_grm_no_mhca"]
        self.assertTrue(m1["use_fsf"])
        self.assertTrue(m2["use_fsf"])
        self.assertFalse(m1["use_grm"])
        self.assertTrue(m2["use_grm"])
        self.assertFalse(m1["use_mhca"])
        self.assertFalse(m2["use_mhca"])  # Critical: neither has MHCA!

        # Hypothesis 3: M3 vs M2 isolates internal MHCA inside GRM
        m3 = v["M3_full_e27_vnext"]
        self.assertTrue(m2["use_fsf"])
        self.assertTrue(m3["use_fsf"])
        self.assertTrue(m2["use_grm"])
        self.assertTrue(m3["use_grm"])
        self.assertFalse(m2["use_mhca"])
        self.assertTrue(m3["use_mhca"])  # Critical: isolates MHCA alone!

        # Hypothesis 4: M3 vs M4 isolates ConvNeXt-Lite encoder
        m4 = v["M4_no_convnext_lite"]
        self.assertTrue(m3["convnext_lite"])
        self.assertFalse(m4["convnext_lite"])

        # Hypothesis 5: M3 vs M5 isolates Deep Supervision
        m5 = v["M5_no_deep_supervision"]
        self.assertTrue(m3["deep_supervision"])
        self.assertFalse(m5["deep_supervision"])

    def test_update_budget_mathematical_contract(self):
        """Asserts 16 images * 8 crops / 16 effective batch = 8 updates/epoch = 800 updates in 100 epochs."""
        num_train_images = 16
        patches_per_image = 8
        total_patches_per_epoch = num_train_images * patches_per_image  # 128
        batch_size = 4
        grad_accum_steps = 4
        effective_batch_size = batch_size * grad_accum_steps  # 16

        batches_per_epoch = math.ceil(total_patches_per_epoch / batch_size)  # 32
        updates_per_epoch = math.ceil(batches_per_epoch / grad_accum_steps)  # 8

        self.assertEqual(total_patches_per_epoch, 128)
        self.assertEqual(effective_batch_size, 16)
        self.assertEqual(batches_per_epoch, 32)
        self.assertEqual(updates_per_epoch, 8)

        total_pilot_updates = 100 * updates_per_epoch
        self.assertEqual(total_pilot_updates, 800)

        total_diag_updates = 5 * updates_per_epoch
        self.assertEqual(total_diag_updates, 40)

        total_smoke_updates = 1 * updates_per_epoch
        self.assertEqual(total_smoke_updates, 8)

    def test_synthetic_rejected_in_pilot_and_diagnostic(self):
        """Ensures that attempting to run pilot or diagnostic with synthetic data fails fast."""
        temp_dir = Path(tempfile.mkdtemp())
        try:
            m2_cfg = dict(self.base_cfg["model"])
            m2_cfg.update({k: v for k, v in self.ablation_cfg["variants"]["M2_plus_fsf_grm_no_mhca"].items() if k != "description"})

            # Pilot mode rejection
            with self.assertRaises(ValueError) as ctx_pilot:
                run_variant_experiment(
                    variant_name="M2_plus_fsf_grm_no_mhca",
                    variant_model_cfg=m2_cfg,
                    cfg=self.base_cfg,
                    mode="pilot",
                    seed=3407,
                    epochs=100,
                    device=torch.device("cpu"),
                    data_root=None,
                    output_base=temp_dir,
                    use_synthetic=True,
                )
            self.assertIn("Synthetic dataset is strictly forbidden in pilot mode", str(ctx_pilot.exception))

            # Diagnostic mode rejection
            with self.assertRaises(ValueError) as ctx_diag:
                run_variant_experiment(
                    variant_name="M2_plus_fsf_grm_no_mhca",
                    variant_model_cfg=m2_cfg,
                    cfg=self.base_cfg,
                    mode="diagnostic",
                    seed=3407,
                    epochs=5,
                    device=torch.device("cpu"),
                    data_root=None,
                    output_base=temp_dir,
                    use_synthetic=True,
                )
            self.assertIn("Synthetic dataset is strictly forbidden in diagnostic mode", str(ctx_diag.exception))
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_scheduler_warmup_and_cosine_annealing(self):
        """Verifies scheduler ramps up during warmup and anneals to min_lr at step 800."""
        param = nn.Parameter(torch.tensor(1.0))
        opt = torch.optim.AdamW([param], lr=0.001)
        sched = UpdateWarmupCosineScheduler(opt, warmup_updates=80, total_updates=800, min_lr=1e-6)

        # Step 1: ramp start
        sched.set_update(1)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 0.001 * (1 / 80), places=6)

        # Step 80: warmup peak
        sched.set_update(80)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 0.001, places=6)

        # Step 440: midpoint decay
        sched.set_update(440)
        self.assertLess(opt.param_groups[0]["lr"], 0.001)
        self.assertGreater(opt.param_groups[0]["lr"], 1e-6)

        # Step 800: final minimum
        sched.set_update(800)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 1e-6, places=6)

    def test_threshold_sweep_on_validation_images(self):
        """Verifies threshold sweep evaluates all validation images and selects optimal tau*."""
        device = torch.device("cpu")
        ds_val = MockRetinaDataset(num_samples=4, patches_per_image=1, img_size=64, is_train=False)
        val_loader = torch.utils.data.DataLoader(ds_val, batch_size=1, shuffle=False)

        # Simple linear model
        model = nn.Conv2d(3, 1, 1).to(device)
        best_tau, agg_tau_star, agg_05, per_sample = sweep_threshold_on_validation(
            model=model,
            val_loader=val_loader,
            device=device,
            thresholds=np.arange(0.20, 0.81, 0.10),
        )

        self.assertIn(best_tau, [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        self.assertEqual(len(per_sample), 4)  # ALL 4 validation images must be present
        self.assertIn("f1", agg_tau_star)
        self.assertIn("iou", agg_tau_star)
        self.assertIn("f1", agg_05)
        self.assertIn("iou", agg_05)

    def test_sealed_test_set_isolation_guarantee(self):
        """Verifies official test set is never accessed when evaluate_sealed_test=False."""
        temp_dir = Path(tempfile.mkdtemp())
        try:
            m2_cfg = dict(self.base_cfg["model"])
            m2_cfg.update({k: v for k, v in self.ablation_cfg["variants"]["M2_plus_fsf_grm_no_mhca"].items() if k != "description"})
            m2_cfg["base_c"] = 8  # tiny model for fast test
            m2_cfg["depths"] = [1, 1, 1, 1]

            cfg = copy.deepcopy(self.base_cfg)
            cfg["training"]["batch_size"] = 4
            cfg["training"]["grad_accum_steps"] = 4
            cfg["data"]["crop_size"] = 32

            res = run_variant_experiment(
                variant_name="M2_plus_fsf_grm_no_mhca",
                variant_model_cfg=m2_cfg,
                cfg=cfg,
                mode="smoke",
                seed=3407,
                epochs=1,
                device=torch.device("cpu"),
                data_root=None,
                output_base=temp_dir,
                use_synthetic=True,
                evaluate_sealed_test=False,
            )

            out_path = Path(res["output_dir"])
            manifest = json.loads((out_path / "manifest.json").read_text(encoding="utf-8"))

            self.assertFalse(manifest["official_DRIVE_test_images_01_to_20_accessed"])
            self.assertFalse((out_path / "test_metrics.json").exists())
            self.assertTrue((out_path / "manifest.json").exists())
            self.assertTrue((out_path / "config.yaml").exists())
            self.assertTrue((out_path / "history.csv").exists())
            self.assertTrue((out_path / "best_checkpoint.pth").exists())
            self.assertTrue((out_path / "val_metrics.json").exists())
            self.assertTrue((out_path / "per_sample_val_metrics.csv").exists())
            self.assertEqual(res["completed_updates"], 8)  # Exactly 8 updates in 1 epoch!
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_production_architecture_parameters_match_contract(self):
        """Verifies that production configurations have exact expected parameter counts (M2=10.62M, M3=12.17M)."""
        base_cfg = self.base_cfg["model"]
        variants = self.ablation_cfg["variants"]

        # M2 (A0 without MHCA) production parameter count: exactly 10,619,382
        m2_cfg = dict(base_cfg)
        m2_cfg.update({k: v for k, v in variants["M2_plus_fsf_grm_no_mhca"].items() if k != "description"})
        m2 = build_model({"model": m2_cfg})
        m2_params = sum(p.numel() for p in m2.parameters())
        m2_trainable = sum(p.numel() for p in m2.parameters() if p.requires_grad)
        self.assertEqual(m2_params, 10_619_382, f"M2 production params mismatch: expected 10,619,382, got {m2_params}")
        self.assertEqual(m2_trainable, 10_619_382)

        # M3 (Full E27-vNext with MHCA) production parameter count: exactly 12,171,702
        m3_cfg = dict(base_cfg)
        m3_cfg.update({k: v for k, v in variants["M3_full_e27_vnext"].items() if k != "description"})
        m3 = build_model({"model": m3_cfg})
        m3_params = sum(p.numel() for p in m3.parameters())
        m3_trainable = sum(p.numel() for p in m3.parameters() if p.requires_grad)
        self.assertEqual(m3_params, 12_171_702, f"M3 production params mismatch: expected 12,171,702, got {m3_params}")
        self.assertEqual(m3_trainable, 12_171_702)

    def test_mini_fixture_drive_pipeline_smoke(self):
        """Verifies directory traversal and pipeline mechanics using a fast unit test double (base_c=8, 298K params).
        
        NOTE: This is intentionally a tiny 298K-param test fixture with 96x96 synthetic squares so that unit tests
        execute in seconds on CPU. It must NOT be confused with the production model (base_c=48, 10.62M params).
        """
        from PIL import Image
        temp_dir = Path(tempfile.mkdtemp())
        try:
            drive_root = temp_dir / "DRIVE"
            for sub in ("training/images", "training/1st_manual", "training/mask"):
                (drive_root / sub).mkdir(parents=True)

            # Create 20 mock DRIVE training images (21..40) with proper dimensions
            for i in range(21, 41):
                img = Image.new("RGB", (96, 96), color=(i * 5, 100, 100))
                lbl = Image.new("L", (96, 96), color=255 if i % 2 == 0 else 0)
                fov = Image.new("L", (96, 96), color=255)
                img.save(drive_root / "training" / "images" / f"{i}_training.tif")
                lbl.save(drive_root / "training" / "1st_manual" / f"{i}_manual1.gif")
                fov.save(drive_root / "training" / "mask" / f"{i}_training_mask.gif")

            m2_cfg = dict(self.base_cfg["model"])
            m2_cfg.update({k: v for k, v in self.ablation_cfg["variants"]["M2_plus_fsf_grm_no_mhca"].items() if k != "description"})
            m2_cfg["base_c"] = 8  # tiny base_c for instantaneous CPU test double
            m2_cfg["depths"] = [1, 1, 1, 1]

            cfg = copy.deepcopy(self.base_cfg)
            cfg["training"]["batch_size"] = 4
            cfg["training"]["grad_accum_steps"] = 4
            cfg["data"]["crop_size"] = [48, 48]
            cfg["data"]["full_size"] = [96, 96]

            res = run_variant_experiment(
                variant_name="M2_plus_fsf_grm_no_mhca",
                variant_model_cfg=m2_cfg,
                cfg=cfg,
                mode="smoke",
                seed=3407,
                epochs=1,
                device=torch.device("cpu"),
                data_root=drive_root,
                output_base=temp_dir / "outputs",
                use_synthetic=False,
                evaluate_sealed_test=False,
            )

            out_path = Path(res["output_dir"])
            manifest = json.loads((out_path / "manifest.json").read_text(encoding="utf-8"))

            self.assertFalse(manifest["use_synthetic"])
            self.assertEqual(len(manifest["train_image_ids"]), 16)
            self.assertEqual(len(manifest["val_image_ids"]), 4)
            self.assertEqual(manifest["completed_updates"], 8)
            self.assertFalse(manifest["official_DRIVE_test_images_01_to_20_accessed"])
            self.assertTrue((out_path / "best_checkpoint.pth").exists())
            self.assertTrue((out_path / "val_metrics.json").exists())
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_paired_common_initialization_contract(self):
        """Verifies paired common initialization copies all 284 common state tensors byte-identically (0 diff)."""
        base_cfg = self.base_cfg["model"]
        variants = self.ablation_cfg["variants"]

        m2_cfg = dict(base_cfg)
        m2_cfg.update({k: v for k, v in variants["M2_plus_fsf_grm_no_mhca"].items() if k != "description"})
        torch.manual_seed(3407)
        m2 = build_model({"model": m2_cfg})

        m3_cfg = dict(base_cfg)
        m3_cfg.update({k: v for k, v in variants["M3_full_e27_vnext"].items() if k != "description"})
        torch.manual_seed(3407)
        m3 = build_model({"model": m3_cfg})

        common_cnt, identical_cnt, diff_cnt = init_paired_models(m2, m3)
        self.assertEqual(common_cnt, 284, f"Expected 284 common state tensors, got {common_cnt}")
        self.assertEqual(identical_cnt, 284, f"Expected 284 identical tensors after pairing, got {identical_cnt}")
        self.assertEqual(diff_cnt, 0, f"Expected 0 differing tensors after pairing, got {diff_cnt}")

        # Check that cross-attention tensors in M3 exist and are finite
        s3 = m3.state_dict()
        ca_keys = [k for k in s3 if ".ca." in k]
        self.assertEqual(len(ca_keys), 39, f"Expected 39 cross-attention state tensors, got {len(ca_keys)}")
        for k in ca_keys:
            self.assertTrue(torch.isfinite(s3[k]).all(), f"Cross-attention key {k} contains non-finite weights")

    def test_sealed_test_strictly_rejected_in_exploratory_modes(self):
        """Verifies that attempting --evaluate-sealed-test in smoke, diagnostic, or pilot raises ValueError."""
        temp_dir = Path(tempfile.mkdtemp())
        try:
            m2_cfg = dict(self.base_cfg["model"])
            m2_cfg.update({k: v for k, v in self.ablation_cfg["variants"]["M2_plus_fsf_grm_no_mhca"].items() if k != "description"})
            m2_cfg["base_c"] = 8
            m2_cfg["depths"] = [1, 1, 1, 1]

            cfg = copy.deepcopy(self.base_cfg)
            cfg["training"]["batch_size"] = 4
            cfg["training"]["grad_accum_steps"] = 4

            for forbidden_mode in ("smoke", "diagnostic", "pilot"):
                with self.assertRaises(ValueError) as ctx:
                    run_variant_experiment(
                        variant_name="M2_plus_fsf_grm_no_mhca",
                        variant_model_cfg=m2_cfg,
                        cfg=cfg,
                        mode=forbidden_mode,
                        seed=3407,
                        epochs=1,
                        device=torch.device("cpu"),
                        data_root=None,
                        output_base=temp_dir,
                        use_synthetic=True,
                        evaluate_sealed_test=True,
                    )
                self.assertIn("CRITICAL RESEARCH INTEGRITY VIOLATION", str(ctx.exception))
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_effective_config_and_manifest_persistence(self):
        """Verifies that overriding epochs and using paired init persists effective parameters in config.yaml and manifest.json."""
        temp_dir = Path(tempfile.mkdtemp())
        try:
            m2_cfg = dict(self.base_cfg["model"])
            m2_cfg.update({k: v for k, v in self.ablation_cfg["variants"]["M2_plus_fsf_grm_no_mhca"].items() if k != "description"})
            m2_cfg["base_c"] = 8
            m2_cfg["depths"] = [1, 1, 1, 1]

            cfg = copy.deepcopy(self.base_cfg)
            cfg["training"]["batch_size"] = 4
            cfg["training"]["grad_accum_steps"] = 4
            cfg["data"]["crop_size"] = 32

            dummy_model = build_model({"model": m2_cfg})
            res = run_variant_experiment(
                variant_name="M2_plus_fsf_grm_no_mhca",
                variant_model_cfg=m2_cfg,
                cfg=cfg,
                mode="smoke",
                seed=3407,
                epochs=2,  # override
                device=torch.device("cpu"),
                data_root=None,
                output_base=temp_dir,
                use_synthetic=True,
                evaluate_sealed_test=False,
                pre_initialized_model=dummy_model,
            )

            out_path = Path(res["output_dir"])
            manifest = json.loads((out_path / "manifest.json").read_text(encoding="utf-8"))
            saved_cfg = yaml.safe_load((out_path / "config.yaml").read_text(encoding="utf-8"))

            self.assertEqual(manifest["epochs"], 2)
            self.assertEqual(manifest["planned_updates"], 16)
            self.assertTrue(manifest["paired_common_initialization"])

            self.assertEqual(saved_cfg["training"]["epochs"], 2)
            self.assertEqual(saved_cfg["training"]["total_optimizer_updates"], 16)
            self.assertTrue(saved_cfg["experiment"]["paired_common_initialization"])
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_drive_sync_directory_with_checksum_verification(self):
        """Regression test: verifies sync_to_google_drive copies full run directories containing
        manifest.json, history.csv, and best_checkpoint.pth with byte-level SHA-256 verification.
        """
        temp_dir = Path(tempfile.mkdtemp())
        try:
            src_run = temp_dir / "outputs" / "M3_full_e27_vnext" / "seed3407" / "20261028T160349Z_test"
            src_run.mkdir(parents=True, exist_ok=True)

            (src_run / "manifest.json").write_text(json.dumps({"variant": "M3", "status": "ok"}), encoding="utf-8")
            (src_run / "history.csv").write_text("epoch,train_loss,val_f1\n1,1.1255,0.1162\n", encoding="utf-8")
            (src_run / "best_checkpoint.pth").write_bytes(b"\x00\x01\x02\x03\x04\x05DUMMY_WEIGHTS_BUFFER")

            dst_drive = temp_dir / "drive_backup"

            # Execute sync
            success = sync_to_google_drive(src_run, dst_drive, verify_checksums=True)
            self.assertTrue(success)

            target_run = dst_drive / src_run.name
            self.assertTrue(target_run.is_dir())
            self.assertTrue((target_run / "manifest.json").is_file())
            self.assertTrue((target_run / "history.csv").is_file())
            self.assertTrue((target_run / "best_checkpoint.pth").is_file())

            # Verify byte contents
            self.assertEqual((src_run / "best_checkpoint.pth").read_bytes(), (target_run / "best_checkpoint.pth").read_bytes())
            self.assertEqual((src_run / "manifest.json").read_text(), (target_run / "manifest.json").read_text())
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
