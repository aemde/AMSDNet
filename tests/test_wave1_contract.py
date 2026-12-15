"""
Unit tests for Wave 1 architectural contract, dataset 3-way/2-way split logic,
and 60-run SSOT registry verification (runs on CPU with or without PyTorch installed).
"""
import ast
import csv
import hashlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from PIL import Image

REPO = Path(__file__).resolve().parent.parent

# Provide lightweight stub if torch is not installed in the local CPU environment
try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ModuleNotFoundError:
    HAS_TORCH = False
    torch_stub = types.ModuleType("torch")
    utils_stub = types.ModuleType("torch.utils")
    data_stub = types.ModuleType("torch.utils.data")

    class _DatasetStub:
        pass

    data_stub.Dataset = _DatasetStub
    utils_stub.data = data_stub
    torch_stub.utils = utils_stub
    sys.modules["torch"] = torch_stub
    sys.modules["torch.utils"] = utils_stub
    sys.modules["torch.utils.data"] = data_stub

from src.data.dataset import RetinalVesselDataset


class TestWave1Contract(unittest.TestCase):
    def test_model_factory_and_parameter_contract(self):
        amsd_src = (REPO / "src/models/amsdnet.py").read_text(encoding="utf-8")
        init_src = (REPO / "src/models/__init__.py").read_text(encoding="utf-8")
        runner_src = (REPO / "scripts/run_multidataset_benchmark.py").read_text(encoding="utf-8")

        # Parse AST to ensure zero syntax errors and explicit m2_lite factory preset
        ast.parse(amsd_src)
        ast.parse(init_src)
        ast.parse(runner_src)

        self.assertIn("def m2_lite(", amsd_src)
        self.assertIn("use_mhca=False", amsd_src)
        self.assertIn("build_amsdnet_m2_lite", init_src)
        self.assertIn("import random", runner_src)
        self.assertIn('split=profile["test_split"]', runner_src)

        trace = json.loads((REPO / "docs/benchmark_evidence/named_modules_shape_trace.json").read_text(encoding="utf-8"))
        self.assertEqual(trace["m2_lite_total_params"], 10_619_382)
        self.assertEqual(trace["m2_encoder_params"], 2_710_896)
        self.assertEqual(trace["m2_decoder_params"], 7_908_486)
        self.assertEqual(trace["m3_mhca_total_params"], 12_171_702)
        self.assertEqual(trace["m3_mhca_delta_params"], 1_552_320)

        if HAS_TORCH:
            from src.models import AMSDNet, FSGNet, HAS_FSGNET, build_amsdnet_m2_lite, build_model
            m2_direct = AMSDNet.m2_lite()
            m2_helper = build_amsdnet_m2_lite()
            m2_factory = build_model({"model": {"name": "AMSDNet_M2_Lite"}})
            m3_legacy = AMSDNet(use_mhca=True)
            self.assertFalse(m2_direct.use_mhca)
            self.assertEqual(sum(p.numel() for p in m2_direct.parameters()), 10_619_382)
            self.assertEqual(sum(p.numel() for p in m2_helper.parameters()), 10_619_382)
            self.assertEqual(sum(p.numel() for p in m2_factory.parameters()), 10_619_382)
            self.assertEqual(sum(p.numel() for p in m3_legacy.parameters()), 12_171_702)
            if HAS_FSGNET and FSGNet is not None:
                fsg = FSGNet(in_channels=3, n_classes=1, base_c=64)
                self.assertEqual(sum(p.numel() for p in fsg.parameters()), 16_852_527)
            else:
                with self.assertRaises(ImportError):
                    build_model({"model": {"name": "FSGNet"}})

    def test_drive_3way_partition_and_sample_ids_filtering(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "DRIVE"
            for split_dir, img_range, suffix in [
                ("training", range(21, 41), "_training"),
                ("test", range(1, 21), "_test"),
            ]:
                (root / split_dir / "images").mkdir(parents=True, exist_ok=True)
                (root / split_dir / "1st_manual").mkdir(parents=True, exist_ok=True)
                (root / split_dir / "mask").mkdir(parents=True, exist_ok=True)
                for idx in img_range:
                    stem = f"{idx:02d}{suffix}"
                    Image.new("RGB", (64, 64), color=(120, 60, 40)).save(root / split_dir / "images" / f"{stem}.tif")
                    Image.new("L", (64, 64), color=255).save(root / split_dir / "1st_manual" / f"{idx:02d}_manual1.gif")
                    Image.new("L", (64, 64), color=255).save(root / split_dir / "mask" / f"{stem}_mask.gif")

            full_train = RetinalVesselDataset(
                data_root=root,
                dataset_name="DRIVE",
                split="train",
                input_size=(64, 64),
                crop_size=32,
                val_ratio=0.0,
                patches_per_image=8,
                require_fov=True,
            )
            self.assertEqual(len(full_train.samples), 20)

            inner_val_ids = ["34_training", "38_training", "39_training", "40_training"]
            train_ids = [s["id"] for s in full_train.samples if s["id"] not in set(inner_val_ids)]

            train_ds = RetinalVesselDataset(
                data_root=root,
                dataset_name="DRIVE",
                split="train",
                input_size=(64, 64),
                crop_size=32,
                val_ratio=0.0,
                patches_per_image=8,
                require_fov=True,
                sample_ids=train_ids,
            )
            val_ds = RetinalVesselDataset(
                data_root=root,
                dataset_name="DRIVE",
                split="train",
                input_size=(64, 64),
                crop_size=None,
                val_ratio=0.0,
                patches_per_image=1,
                require_fov=True,
                sample_ids=inner_val_ids,
            )
            test_ds = RetinalVesselDataset(
                data_root=root,
                dataset_name="DRIVE",
                split="test",
                input_size=(64, 64),
                crop_size=None,
                val_ratio=0.0,
                patches_per_image=1,
                require_fov=True,
            )

            self.assertEqual(len(train_ds.samples), 16)
            self.assertEqual(len(train_ds), 128)
            self.assertEqual(len(val_ds.samples), 4)
            self.assertEqual(len(test_ds.samples), 20)
            self.assertTrue(set(s["id"] for s in train_ds.samples).isdisjoint(set(s["id"] for s in val_ds.samples)))
            self.assertTrue(set(s["id"] for s in train_ds.samples).isdisjoint(set(s["id"] for s in test_ds.samples)))

    def test_canonical_registry_and_claims_ssot(self):
        reg_csv = REPO / "docs/benchmark_evidence/canonical_60runs_registry.csv"
        claims_json = REPO / "docs/benchmark_evidence/canonical_claims.json"
        with open(reg_csv, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 60)

        for r in rows:
            self.assertGreater(int(r["total_params"]), 0)
            mp = REPO / r["manifest_relpath"]
            hp = mp.parent / "history.csv"
            self.assertNotIn(b"\r\n", mp.read_bytes())
            self.assertNotIn(b"\r\n", hp.read_bytes())
            self.assertEqual(hashlib.sha256(mp.read_bytes()).hexdigest(), r["manifest_sha256"])
            self.assertEqual(hashlib.sha256(hp.read_bytes()).hexdigest(), r["history_csv_sha256"])

        claims = json.loads(claims_json.read_text(encoding="utf-8"))
        drive_res = claims["quantitative_results"]["DRIVE_Sealed_Test"]
        self.assertEqual(drive_res["F1_tau_star"]["M2"], "0.8212 ± 0.0014")
        self.assertEqual(drive_res["F1_050"]["M3"], "0.8190 ± 0.0051")
        self.assertEqual(drive_res["IoU_tau_star"]["M3"], "0.6918 ± 0.0084")
        self.assertEqual(drive_res["Specificity_tau_star"]["M3"], "0.9786 ± 0.0022")
        self.assertEqual(drive_res["AUC_ROC"]["M3"], "0.9784 ± 0.0017")
        self.assertEqual(drive_res["F1_tau_star"]["wins_m2_vs_m3"], "7/10")
        self.assertEqual(claims["quantitative_results"]["HRF"]["F1_050"]["w_p"], 0.8125)


if __name__ == "__main__":
    unittest.main()
