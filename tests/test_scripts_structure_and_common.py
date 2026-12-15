import ast
import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts._common import (
    CANONICAL_DATASET_PROFILES,
    CANONICAL_VARIANT_CONFIGS,
    VARIANT_DISPLAY_NAMES,
    build_error_map_rgb,
    compute_confusion_counts,
    file_sha256,
    get_model_config,
)
from scripts.export_colab_audit_bundle import (
    DATASET_PROFILES as BUNDLE_DATASET_PROFILES,
    MODEL_CONFIGS as BUNDLE_MODEL_CONFIGS,
    sha256_prefix,
)
from scripts.export_non_drive_error_maps_colab import compute_error_map_rgb
from scripts.generate_unified_visual_report import (
    _compute_binary_pixel_metrics,
    calculate_metrics_single,
    create_error_map,
)
from scripts.run_component_ablation import (
    ABLATION_VARIANT_CONFIGS,
    CANONICAL_DRIVE_SEEDS_10,
    CANONICAL_DRIVE_SEEDS_5,
    DEFAULT_ABLATION_VARIANTS,
    compute_ablation_summary_and_contrasts,
    flush_ablation_outputs,
    get_ablation_model_config,
    load_canonical_m2_drive_rows,
)


class TestScriptsStructureAndCommon(unittest.TestCase):
    def test_scripts_layout_and_lf_line_endings(self):
        scripts_dir = REPO / "scripts"
        expected_active_scripts = {
            "_common.py",
            "compute_significance.py",
            "evaluate_official_test_set.py",
            "export_colab_audit_bundle.py",
            "export_non_drive_error_maps_colab.py",
            "generate_unified_visual_report.py",
            "generate_wave2_figures.py",
            "profile_model.py",
            "run_component_ablation.py",
            "run_multidataset_benchmark.py",
            "setup_upstream_fsgnet.py",
        }
        actual_py = {p.name for p in scripts_dir.glob("*.py")}
        self.assertEqual(actual_py, expected_active_scripts)
        self.assertTrue((scripts_dir / "README.md").is_file())
        self.assertTrue((REPO / "README.md").is_file())
        self.assertTrue((REPO / "LICENSE").is_file())

        for py_path in sorted(scripts_dir.glob("*.py")):
            raw = py_path.read_bytes()
            ast.parse(raw.decode("utf-8"), filename=str(py_path))

        for rel in (
            "README.md",
            "LICENSE",
            "scripts/_common.py",
            "scripts/README.md",
            "scripts/compute_significance.py",
            "scripts/evaluate_official_test_set.py",
            "scripts/export_non_drive_error_maps_colab.py",
            "scripts/generate_unified_visual_report.py",
            "scripts/run_component_ablation.py",
            "notebooks/01_colab_reproduce_amsdnet.ipynb",
            "notebooks/02_colab_pro_component_ablation.ipynb",
            "tests/test_scripts_structure_and_common.py",
        ):
            data = (REPO / rel).read_bytes()
            self.assertNotIn(b"\r\n", data, f"CRLF found in {rel}")

    def test_variant_config_lookup_and_isolation(self):
        self.assertEqual(set(CANONICAL_DATASET_PROFILES), {"DRIVE", "STARE", "CHASE_DB1", "HRF"})
        self.assertTrue(CANONICAL_DATASET_PROFILES["DRIVE"]["require_fov"])
        self.assertFalse(CANONICAL_DATASET_PROFILES["STARE"]["require_fov"])

        m2_cfg = get_model_config("M2_plus_fsf_grm_no_mhca")
        m3_cfg = get_model_config("M3_full_e27_vnext")
        fsg_cfg = get_model_config("fsgnet_official")
        alias_cfg = get_model_config("FSGNet")

        self.assertFalse(m2_cfg["use_mhca"])
        self.assertTrue(m3_cfg["use_mhca"])
        self.assertEqual(fsg_cfg, alias_cfg)
        self.assertEqual(set(VARIANT_DISPLAY_NAMES), set(CANONICAL_VARIANT_CONFIGS))

        m2_cfg["depths"].append(99)
        self.assertEqual(CANONICAL_VARIANT_CONFIGS["M2_plus_fsf_grm_no_mhca"]["model"]["depths"], [1, 1, 2, 1])

        with self.assertRaises(ValueError):
            get_model_config("unknown_variant")

        self.assertIs(BUNDLE_DATASET_PROFILES, CANONICAL_DATASET_PROFILES)
        self.assertIs(BUNDLE_MODEL_CONFIGS, CANONICAL_VARIANT_CONFIGS)

    def test_file_sha256_and_bundle_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "sample.bin"
            payload = b"amsdnet-common-hash-check"
            sample.write_bytes(payload)
            expected = hashlib.sha256(payload).hexdigest()

            self.assertEqual(file_sha256(sample), expected)
            self.assertEqual(file_sha256(sample, prefix_len=16), expected[:16])
            self.assertEqual(sha256_prefix(sample, length=16), expected[:16])
            self.assertEqual(file_sha256(Path(tmp) / "missing.bin"), "missing")

    def test_confusion_and_error_map_wrappers(self):
        pred = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
        gt = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        mask = np.array([[1.0, 1.0], [1.0, 0.0]], dtype=np.float32)

        counts = compute_confusion_counts(pred > 0.5, gt > 0.5, mask > 0.5, eps=0.0)
        self.assertEqual((counts["tp"], counts["fp"], counts["fn"], counts["tn"]), (1, 1, 1, 0))
        self.assertEqual(counts["active_pixels"], 3)
        self.assertAlmostEqual(counts["f1"], 0.5, places=7)

        empty_stats = compute_confusion_counts(np.zeros((2, 2)), np.zeros((2, 2)), eps=0.0)
        self.assertEqual(empty_stats["f1"], 0.0)
        self.assertEqual(empty_stats["sensitivity"], 0.0)

        err_common, err_counts = build_error_map_rgb(pred, gt, mask, eps=0.0)
        self.assertEqual(tuple(err_common[0, 0]), (34, 197, 94))
        self.assertEqual(tuple(err_common[0, 1]), (239, 68, 68))
        self.assertEqual(tuple(err_common[1, 0]), (59, 130, 246))
        self.assertEqual(tuple(err_common[1, 1]), (0, 0, 0))
        self.assertEqual(err_counts["f1"], 0.5)

        err_report = create_error_map(pred, gt, mask)
        self.assertTrue(np.array_equal(err_report, err_common))

        metrics_single = calculate_metrics_single(pred, gt, mask)
        self.assertEqual((metrics_single["tp"], metrics_single["fp"], metrics_single["fn"]), (1, 1, 1))
        self.assertAlmostEqual(metrics_single["f1"], 0.5, places=6)

        err_non_drive, counts_nd = compute_error_map_rgb(
            pred_bin=(pred > 0.5).astype(np.uint8) * 255,
            gt_bin=(gt > 0.5).astype(np.uint8) * 255,
            fov_mask=(mask > 0.5).astype(np.uint8) * 255,
        )
        self.assertEqual(tuple(err_non_drive[0, 0]), (0, 220, 90))
        self.assertEqual(tuple(err_non_drive[0, 1]), (235, 50, 50))
        self.assertEqual(tuple(err_non_drive[1, 0]), (60, 130, 255))
        self.assertEqual(tuple(err_non_drive[1, 1]), (0, 0, 0))
        self.assertEqual(counts_nd["TP"], 1)
        self.assertEqual(counts_nd["FP"], 1)
        self.assertEqual(counts_nd["FN"], 1)
        self.assertEqual(counts_nd["TN"], 0)
        self.assertEqual(counts_nd["active_fov_pixels"], 3)
        self.assertAlmostEqual(counts_nd["f1_from_pixels"], 0.5, places=6)

        gt_rgb = np.array([[[255, 255, 255], [0, 0, 0]], [[255, 255, 255], [0, 0, 0]]], dtype=np.uint8)
        pr_rgb = np.array([[[255, 255, 255], [255, 255, 255]], [[0, 0, 0], [0, 0, 0]]], dtype=np.uint8)
        pix_metrics = _compute_binary_pixel_metrics(gt_rgb, pr_rgb)
        self.assertEqual((pix_metrics["tp"], pix_metrics["fp"], pix_metrics["fn"], pix_metrics["tn"]), (1, 1, 1, 1))

    def test_component_ablation_configs_notebook_and_paired_summary(self):
        expected_variants = {
            "M0_vanilla_cnn",
            "M1_convnext_base",
            "M1b_convnext_plus_fsf",
            "M4_no_deep_supervision",
            "M4b_standard_3x3_enc_plus_fsf_grm",
        }
        self.assertEqual(set(ABLATION_VARIANT_CONFIGS), expected_variants)
        self.assertEqual(len(DEFAULT_ABLATION_VARIANTS), 5)
        self.assertEqual(set(DEFAULT_ABLATION_VARIANTS), expected_variants)
        self.assertEqual(len(CANONICAL_DRIVE_SEEDS_10), 10)
        m0 = get_ablation_model_config("M0_vanilla_cnn")
        m1 = get_ablation_model_config("M1_convnext_base")
        m4 = get_ablation_model_config("M4_no_deep_supervision")
        self.assertFalse(m0["convnext_lite"])
        self.assertTrue(m1["convnext_lite"])
        self.assertFalse(m1["use_fsf"])
        self.assertFalse(m4["deep_supervision"])
        self.assertTrue(m4["use_grm"])
        self.assertFalse(m4["use_mhca"])

        nb_path = REPO / "notebooks" / "02_colab_pro_component_ablation.ipynb"
        nb_obj = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(nb_obj.get("cells", [])), 10)
        nb_text = nb_path.read_text(encoding="utf-8")
        self.assertIn("scripts/run_component_ablation.py", nb_text)
        cells_src = "\n".join("".join(c.get("source", [])) for c in nb_obj.get("cells", []))
        self.assertIn("PRESET = 'full_5variants_10seeds'", cells_src)
        self.assertIn("RUN_TRAINING = True", cells_src)
        self.assertIn("TEST_SCOPE = 'core'", cells_src)
        self.assertIn("Component_Ablations_Summary_Bundle.zip", cells_src)

        m2_rows = load_canonical_m2_drive_rows()
        self.assertEqual(len(m2_rows), 10)
        fake_runs = [
            {
                "dataset": "DRIVE",
                "variant": "M0_vanilla_cnn",
                "seed": seed,
                "f1_tau": 0.7950 + 0.001 * i,
                "f1_05": 0.7930 + 0.001 * i,
                "iou_tau": 0.6600,
                "cldice_tau": 0.7900,
                "auc_roc": 0.9680,
            }
            for i, seed in enumerate(CANONICAL_DRIVE_SEEDS_5)
        ]
        summary_rows, contrast_rows = compute_ablation_summary_and_contrasts(fake_runs, m2_rows_by_seed=m2_rows)
        by_var = {r["variant"]: r for r in summary_rows}
        self.assertEqual(by_var["M0_vanilla_cnn"]["n_seeds"], 5)
        self.assertEqual(by_var["M2_plus_fsf_grm_no_mhca"]["n_seeds"], 10)
        self.assertTrue(any(c["contrast"] == "M2_plus_fsf_grm_no_mhca - M0_vanilla_cnn" and c["n_paired_seeds"] == 5 for c in contrast_rows))

        with tempfile.TemporaryDirectory() as td:
            out_base = Path(td) / "out"
            gdrive_dir = Path(td) / "gdrive"
            partial_summary, _ = flush_ablation_outputs(fake_runs[:1], out_base, gdrive_sync=gdrive_dir, m2_rows=m2_rows)
            self.assertTrue(any(r["variant"] == "M0_vanilla_cnn" and r["n_seeds"] == 1 for r in partial_summary))
            for folder in (out_base, gdrive_dir):
                for csv_name in (
                    "ablation_drive_sealed_runs.csv",
                    "ablation_summary_vs_m2.csv",
                    "ablation_pairwise_comparisons.csv",
                ):
                    csv_path = folder / csv_name
                    self.assertTrue(csv_path.exists(), f"Missing flushed CSV: {csv_path}")
                    self.assertGreater(csv_path.stat().st_size, 0, f"Empty flushed CSV: {csv_path}")

        ab_dir = REPO / "docs" / "benchmark_evidence" / "component_ablation_drive_10seeds"
        with (ab_dir / "ablation_drive_sealed_runs.csv").open(encoding="utf-8") as f:
            ab_runs = list(csv.DictReader(f))
        self.assertEqual(len(ab_runs), 50)
        with (ab_dir / "ablation_pairwise_comparisons.csv").open(encoding="utf-8") as f:
            ab_contrasts = list(csv.DictReader(f))
        self.assertEqual(len(ab_contrasts), 32)
        self.assertTrue(
            any(
                c["contrast"] == "M1b_convnext_plus_fsf - M1_convnext_base"
                and c["metric"] == "clDice"
                and float(c["p_wilcoxon"]) == 0.0371
                for c in ab_contrasts
            )
        )

    def test_ablation_scipy_statistics_and_scale_invariants(self):
        from scipy import stats

        ab_dir = REPO / "docs" / "benchmark_evidence" / "component_ablation_drive_10seeds"
        with (ab_dir / "ablation_drive_sealed_runs.csv").open(encoding="utf-8") as f:
            ab_runs = list(csv.DictReader(f))
        with (REPO / "docs" / "benchmark_evidence" / "drive_amsdnet_m2_sealed_test_10seeds.csv").open(encoding="utf-8") as f:
            m2_runs = list(csv.DictReader(f))
        with (ab_dir / "ablation_pairwise_comparisons.csv").open(encoding="utf-8") as f:
            pw_rows = list(csv.DictReader(f))

        seeds = sorted({int(r["seed"]) for r in ab_runs})
        self.assertEqual(len(seeds), 10)
        by_var_seed = {}
        for r in ab_runs:
            by_var_seed.setdefault(r["variant"], {})[int(r["seed"])] = {
                "F1@tau*": float(r["f1_tau"]),
                "F1@0.50": float(r["f1_05"]),
                "clDice": float(r["cldice_tau"]),
                "AUC-ROC": float(r["auc_roc"]),
            }
        by_var_seed["M2_plus_fsf_grm_no_mhca"] = {
            int(r["seed"]): {
                "F1@tau*": float(r["f1"]),
                "F1@0.50": float(r["f1_05"]),
                "clDice": float(r["cldice"]),
                "AUC-ROC": float(r["auc_roc"]),
            }
            for r in m2_runs
        }

        self.assertEqual(len(pw_rows), 32)
        for row in pw_rows:
            var_a, var_b = [x.strip() for x in row["contrast"].split(" - ")]
            metric = row["metric"]
            a_vals = np.array([by_var_seed[var_a][s][metric] for s in seeds], dtype=float)
            b_vals = np.array([by_var_seed[var_b][s][metric] for s in seeds], dtype=float)
            t_res = stats.ttest_rel(a_vals, b_vals)
            w_res = stats.wilcoxon(a_vals, b_vals, zero_method="wilcox", method="exact")
            self.assertAlmostEqual(round(float(t_res.pvalue), 4), float(row["p_ttest"]), places=4)
            self.assertAlmostEqual(round(float(w_res.pvalue), 4), float(row["p_wilcoxon"]), places=4)

        cldice_rows = [r for r in pw_rows if r["metric"] == "clDice"]
        self.assertEqual(len(cldice_rows), 8)
        pvals_sorted = sorted((float(r["p_wilcoxon"]), r["contrast"]) for r in cldice_rows)
        m = len(pvals_sorted)
        raw_bh = [min(1.0, p * m / rank) for rank, (p, _) in enumerate(pvals_sorted, 1)]
        q_bh = []
        running_min = 1.0
        for val in reversed(raw_bh):
            running_min = min(running_min, val)
            q_bh.append(running_min)
        q_bh = list(reversed(q_bh))
        top_p, top_contrast = pvals_sorted[0]
        self.assertEqual(top_contrast, "M1b_convnext_plus_fsf - M1_convnext_base")
        self.assertAlmostEqual(top_p, 0.0371, places=4)
        self.assertAlmostEqual(round(q_bh[0], 4), 0.2968, places=4)
        self.assertGreater(q_bh[0], 0.05)

        m2_f1 = [by_var_seed["M2_plus_fsf_grm_no_mhca"][s]["F1@tau*"] for s in seeds]
        m4b_f1 = [by_var_seed["M4b_standard_3x3_enc_plus_fsf_grm"][s]["F1@tau*"] for s in seeds]
        fligner_res = stats.fligner(m2_f1, m4b_f1)
        levene_res = stats.levene(m2_f1, m4b_f1, center="median")
        self.assertAlmostEqual(round(float(fligner_res.pvalue), 4), 0.2132, places=4)
        self.assertAlmostEqual(round(float(levene_res.pvalue), 4), 0.2600, places=4)
        self.assertGreater(fligner_res.pvalue, 0.05)


if __name__ == "__main__":
    unittest.main()
