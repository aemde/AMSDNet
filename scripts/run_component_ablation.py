#!/usr/bin/env python3
"""Controlled Component Ablation Runner (M0, M1, M1b, M4, M4b) on Sealed 3-Way DRIVE.

Executes isolated architectural ablations under the exact canonical DRIVE 3-way
protocol (16 train / 4 inner val [34,38,39,40_training] / 20 sealed official test,
384x384 crop, effective batch size 16, 100 epochs, 0.5 BCE + 0.5 SoftDice) by
delegating training/evaluation cleanly to ``scripts.run_multidataset_benchmark``.

Supports lazy torch/benchmark imports so lightweight CPU environments and unit
tests can inspect ``ABLATION_VARIANT_CONFIGS`` and paired statistics helpers
without requiring a GPU runtime.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.compute_significance import (
    bootstrap_ci,
    compute_cohens_d,
    paired_ttest,
    paired_wilcoxon,
)

CANONICAL_DRIVE_SEEDS_5: List[int] = [3407, 42, 2026, 1234, 777]
CANONICAL_DRIVE_SEEDS_10: List[int] = [3407, 42, 2026, 1234, 777, 999, 101, 2024, 888, 555]
CANONICAL_M2_DRIVE_CSV = WORKSPACE_ROOT / "docs" / "benchmark_evidence" / "drive_amsdnet_m2_sealed_test_10seeds.csv"

ABLATION_VARIANT_CONFIGS: Dict[str, Dict[str, Any]] = {
    "M0_vanilla_cnn": {
        "display_name": "M0 (Vanilla 3x3 CNN, No FSF/GRM/DS)",
        "ablation_role": "Baseline 3x3 encoder + 2-scale skip decoder (no ConvNeXt-Lite, FSF, GRM, MHCA, DS)",
        "model": {
            "name": "AMSDNet",
            "in_channels": 3,
            "n_classes": 1,
            "base_c": 48,
            "depths": [1, 1, 2, 1],
            "kernel_size": 7,
            "attn_heads": 4,
            "attn_ds": 2,
            "grm_alpha": 0.05,
            "use_mhca": False,
            "use_fsf": False,
            "use_grm": False,
            "convnext_lite": False,
            "deep_supervision": False,
        },
    },
    "M1_convnext_base": {
        "display_name": "M1 (ConvNeXt-Lite Only, No FSF/GRM/DS)",
        "ablation_role": "Isolates ConvNeXt-Lite backbone relative to M0_vanilla_cnn",
        "model": {
            "name": "AMSDNet",
            "in_channels": 3,
            "n_classes": 1,
            "base_c": 48,
            "depths": [1, 1, 2, 1],
            "kernel_size": 7,
            "attn_heads": 4,
            "attn_ds": 2,
            "grm_alpha": 0.05,
            "use_mhca": False,
            "use_fsf": False,
            "use_grm": False,
            "convnext_lite": True,
            "deep_supervision": False,
        },
    },
    "M1b_convnext_plus_fsf": {
        "display_name": "M1b (ConvNeXt-Lite + FSF-Lite + DS, No GRM)",
        "ablation_role": "Isolates GRM-Lite directly when compared against M2_plus_fsf_grm_no_mhca",
        "model": {
            "name": "AMSDNet",
            "in_channels": 3,
            "n_classes": 1,
            "base_c": 48,
            "depths": [1, 1, 2, 1],
            "kernel_size": 7,
            "attn_heads": 4,
            "attn_ds": 2,
            "grm_alpha": 0.05,
            "use_mhca": False,
            "use_fsf": True,
            "use_grm": False,
            "convnext_lite": True,
            "deep_supervision": True,
        },
    },
    "M4_no_deep_supervision": {
        "display_name": "M4 (M2 Lite Without Deep Supervision)",
        "ablation_role": "Isolates Deep Supervision heads [0.4, 0.2] relative to M2_plus_fsf_grm_no_mhca",
        "model": {
            "name": "AMSDNet",
            "in_channels": 3,
            "n_classes": 1,
            "base_c": 48,
            "depths": [1, 1, 2, 1],
            "kernel_size": 7,
            "attn_heads": 4,
            "attn_ds": 2,
            "grm_alpha": 0.05,
            "use_mhca": False,
            "use_fsf": True,
            "use_grm": True,
            "convnext_lite": True,
            "deep_supervision": False,
        },
    },
    "M4b_standard_3x3_enc_plus_fsf_grm": {
        "display_name": "M4b (3x3 ConvBNAct + FSF-Lite + GRM-Lite + DS)",
        "ablation_role": "Isolates ConvNeXt-Lite on top of FSF-Lite + GRM-Lite + DS relative to M2 Lite",
        "model": {
            "name": "AMSDNet",
            "in_channels": 3,
            "n_classes": 1,
            "base_c": 48,
            "depths": [1, 1, 2, 1],
            "kernel_size": 7,
            "attn_heads": 4,
            "attn_ds": 2,
            "grm_alpha": 0.05,
            "use_mhca": False,
            "use_fsf": True,
            "use_grm": True,
            "convnext_lite": False,
            "deep_supervision": True,
        },
    },
}

DEFAULT_ABLATION_VARIANTS: List[str] = [
    "M0_vanilla_cnn",
    "M1_convnext_base",
    "M1b_convnext_plus_fsf",
    "M4_no_deep_supervision",
    "M4b_standard_3x3_enc_plus_fsf_grm",
]

PAIRWISE_ISOLATION_CONTRASTS: List[Tuple[str, str, str]] = [
    ("M1_convnext_base", "M0_vanilla_cnn", "ConvNeXt-Lite backbone (no FSF/GRM/DS)"),
    ("M1b_convnext_plus_fsf", "M1_convnext_base", "FSF-Lite + DS on top of ConvNeXt-Lite"),
    ("M2_plus_fsf_grm_no_mhca", "M1b_convnext_plus_fsf", "GRM-Lite (alpha=0.05) on top of ConvNeXt+FSF+DS"),
    ("M2_plus_fsf_grm_no_mhca", "M4_no_deep_supervision", "Deep Supervision auxiliary heads [1.0, 0.4, 0.2]"),
    ("M2_plus_fsf_grm_no_mhca", "M4b_standard_3x3_enc_plus_fsf_grm", "ConvNeXt-Lite vs 3x3 encoder with FSF+GRM+DS"),
    ("M4b_standard_3x3_enc_plus_fsf_grm", "M0_vanilla_cnn", "FSF-Lite + GRM-Lite + DS on top of 3x3 encoder"),
]


def get_ablation_model_config(variant: str) -> Dict[str, Any]:
    """Returns a deep copy of an ablation model config dictionary."""
    if variant not in ABLATION_VARIANT_CONFIGS:
        raise ValueError(f"Unknown ablation variant: {variant}")
    return copy.deepcopy(ABLATION_VARIANT_CONFIGS[variant]["model"])


def load_canonical_m2_drive_rows(csv_path: Path = CANONICAL_M2_DRIVE_CSV) -> Dict[int, Dict[str, Any]]:
    """Loads canonical 10-seed M2 Lite DRIVE sealed-test rows indexed by integer seed."""
    rows_by_seed: Dict[int, Dict[str, Any]] = {}
    with open(csv_path, "r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            seed = int(raw["seed"])
            rows_by_seed[seed] = {
                "dataset": raw["dataset"],
                "variant": "M2_plus_fsf_grm_no_mhca",
                "architecture": "AMSD-Net (Proposed M2)",
                "seed": seed,
                "split_protocol": raw["split_protocol"],
                "best_epoch": int(raw["best_epoch"]),
                "optimal_tau": float(raw["optimal_tau"]),
                "f1_tau": float(raw["f1"]),
                "f1_05": float(raw["f1_05"]),
                "iou_tau": float(raw["iou"]),
                "acc_tau": float(raw["accuracy"]),
                "sen_tau": float(raw["sensitivity"]),
                "spe_tau": float(raw["specificity"]),
                "cldice_tau": float(raw["cldice"]),
                "auc_roc": float(raw["auc_roc"]),
                "train_time_min": float("nan"),
                "source": str(csv_path.name),
            }
    return rows_by_seed


def compute_ablation_summary_and_contrasts(
    runs: Iterable[Dict[str, Any]],
    m2_rows_by_seed: Optional[Dict[int, Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Builds per-variant aggregate stats and paired component isolation contrasts."""
    grouped: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for row in runs:
        grouped.setdefault(row["variant"], {})[int(row["seed"])] = row
    if m2_rows_by_seed and "M2_plus_fsf_grm_no_mhca" not in grouped:
        grouped["M2_plus_fsf_grm_no_mhca"] = dict(m2_rows_by_seed)

    summary_rows: List[Dict[str, Any]] = []
    for variant, by_seed in grouped.items():
        seeds_sorted = sorted(by_seed.keys())
        f1_vals = np.array([by_seed[s]["f1_tau"] for s in seeds_sorted], dtype=float)
        f1_05_vals = np.array([by_seed[s]["f1_05"] for s in seeds_sorted], dtype=float)
        iou_vals = np.array([by_seed[s]["iou_tau"] for s in seeds_sorted], dtype=float)
        cld_vals = np.array([by_seed[s]["cldice_tau"] for s in seeds_sorted], dtype=float)
        auc_vals = np.array([by_seed[s]["auc_roc"] for s in seeds_sorted], dtype=float)
        ddof = 1 if len(seeds_sorted) > 1 else 0
        summary_rows.append({
            "variant": variant,
            "n_seeds": len(seeds_sorted),
            "f1_tau_mean": round(float(np.mean(f1_vals)), 4),
            "f1_tau_std": round(float(np.std(f1_vals, ddof=ddof)), 4),
            "f1_05_mean": round(float(np.mean(f1_05_vals)), 4),
            "f1_05_std": round(float(np.std(f1_05_vals, ddof=ddof)), 4),
            "iou_tau_mean": round(float(np.mean(iou_vals)), 4),
            "cldice_mean": round(float(np.mean(cld_vals)), 4),
            "auc_roc_mean": round(float(np.mean(auc_vals)), 4),
        })

    contrast_rows: List[Dict[str, Any]] = []
    # Auto-add direct comparison vs canonical M2 Lite for every executed variant
    dynamic_contrasts = list(PAIRWISE_ISOLATION_CONTRASTS)
    if "M2_plus_fsf_grm_no_mhca" in grouped:
        existing_pairs = {(a, b) for a, b, _ in dynamic_contrasts}
        for variant in grouped:
            if variant != "M2_plus_fsf_grm_no_mhca" and ("M2_plus_fsf_grm_no_mhca", variant) not in existing_pairs:
                dynamic_contrasts.append(("M2_plus_fsf_grm_no_mhca", variant, f"M2 Lite vs {variant}"))

    for var_a, var_b, hypothesis in dynamic_contrasts:
        if var_a not in grouped or var_b not in grouped:
            continue
        common_seeds = sorted(set(grouped[var_a]).intersection(grouped[var_b]))
        if not common_seeds:
            continue
        for metric_key, metric_label in (("f1_tau", "F1@tau*"), ("f1_05", "F1@0.50"), ("auc_roc", "AUC-ROC"), ("cldice_tau", "clDice")):
            vals_a = np.array([grouped[var_a][s][metric_key] for s in common_seeds], dtype=float)
            vals_b = np.array([grouped[var_b][s][metric_key] for s in common_seeds], dtype=float)
            diff = vals_a - vals_b
            wins_a = int(np.sum(vals_a > vals_b))
            if len(common_seeds) >= 2:
                t_stat, t_p = paired_ttest(vals_a, vals_b)
                w_stat, w_p = paired_wilcoxon(vals_a, vals_b)
                d_z = compute_cohens_d(vals_a, vals_b)
                ci_low, ci_high = bootstrap_ci(diff)
            else:
                t_stat, t_p, w_stat, w_p, d_z = 0.0, 1.0, 0.0, 1.0, 0.0
                ci_low, ci_high = float(diff[0]), float(diff[0])
            contrast_rows.append({
                "contrast": f"{var_a} - {var_b}",
                "isolated_component": hypothesis,
                "metric": metric_label,
                "n_paired_seeds": len(common_seeds),
                "mean_a": round(float(np.mean(vals_a)), 4),
                "mean_b": round(float(np.mean(vals_b)), 4),
                "delta_a_minus_b": round(float(np.mean(diff)), 4),
                "win_rate_a_gt_b": f"{wins_a}/{len(common_seeds)}",
                "ci_95": f"[{ci_low:+.4f}, {ci_high:+.4f}]",
                "t_stat": round(t_stat, 3),
                "p_ttest": round(t_p, 4),
                "w_stat": round(w_stat, 1),
                "p_wilcoxon": round(w_p, 4),
                "cohens_dz": round(d_z, 2),
            })

    return summary_rows, contrast_rows


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _check_existing_ablation_run(
    search_dirs: List[Path],
    variant_name: str,
    seed: int,
    target_updates: int,
) -> Optional[Dict[str, Any]]:
    """Checks for a previously completed ablation run and loads full metrics from val_metrics.json."""
    for s_dir in search_dirs:
        if not s_dir.exists():
            continue
        for pat in (
            s_dir / "DRIVE" / variant_name / f"seed{seed}" / "**" / "manifest.json",
            s_dir / variant_name / f"seed{seed}" / "**" / "manifest.json",
        ):
            for mf_str in sorted(Path(s_dir).glob(str(pat.relative_to(s_dir)))):
                mf_path = Path(mf_str)
                run_dir = mf_path.parent
                if not (run_dir / "best_checkpoint.pth").exists():
                    continue
                try:
                    existing = json.loads(mf_path.read_text(encoding="utf-8"))
                    if existing.get("dataset", "").upper() != "DRIVE" or existing.get("variant") != variant_name:
                        continue
                    if int(existing.get("seed", -1)) != int(seed):
                        continue
                    completed_upd = int(existing.get("completed_updates", 0))
                    recorded_ep = int(existing.get("epochs", 0))
                    if completed_upd <= 0 or (target_updates > 0 and completed_upd != target_updates and recorded_ep < 100):
                        continue
                    val_p = run_dir / "val_metrics.json"
                    agg_tau: Dict[str, Any] = {}
                    agg_05: Dict[str, Any] = {}
                    if val_p.exists():
                        vs = json.loads(val_p.read_text(encoding="utf-8"))
                        agg_tau = vs.get("final_eval_metrics_at_tau_star", {})
                        agg_05 = vs.get("final_eval_metrics_at_05", {})
                    return {
                        "dataset": "DRIVE",
                        "variant": variant_name,
                        "architecture": existing.get("architecture", variant_name),
                        "seed": seed,
                        "split_protocol": existing.get("split_protocol", "3way_train_innerval_sealedtest"),
                        "best_epoch": existing.get("best_epoch"),
                        "optimal_tau": float(existing["optimal_tau_star"]),
                        "f1_tau": float(agg_tau.get("f1", existing["eval_f1_tau_star"])),
                        "f1_05": float(agg_05.get("f1", existing["eval_f1_05"])),
                        "iou_tau": float(agg_tau.get("iou", existing.get("test_iou_tau", float("nan")))),
                        "acc_tau": float(agg_tau.get("accuracy", existing.get("test_acc_tau", float("nan")))),
                        "sen_tau": float(agg_tau.get("sensitivity", float("nan"))),
                        "spe_tau": float(agg_tau.get("specificity", float("nan"))),
                        "cldice_tau": float(agg_tau.get("cldice", float("nan"))),
                        "auc_roc": float(agg_tau.get("auc_roc", float("nan"))),
                        "train_time_min": float(existing.get("train_time_min", float("nan"))),
                    }
                except Exception:
                    continue
    return None


def profile_ablation_models(variants: List[str], device_str: str) -> List[Dict[str, Any]]:
    """Profiles parameter counts, CUDA Event latency (608x608 FP32), FPS, and peak VRAM."""
    import gc
    import torch
    from src.models import build_model

    device = torch.device(device_str)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    rows: List[Dict[str, Any]] = []
    for variant in variants:
        if variant == "M2_plus_fsf_grm_no_mhca":
            from scripts._common import get_model_config
            spec = {"model": get_model_config(variant)}
        else:
            spec = ABLATION_VARIANT_CONFIGS[variant]
        model = build_model(spec).to(device).float().eval()
        total_params = sum(p.numel() for p in model.parameters())
        latency_ms = None
        fps = None
        peak_vram_mb = None
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            x = torch.randn(1, 3, 608, 608, device=device, dtype=torch.float32)
            with torch.inference_mode():
                for _ in range(10):
                    _ = model(x)
                torch.cuda.synchronize()
                start_ev = torch.cuda.Event(enable_timing=True)
                end_ev = torch.cuda.Event(enable_timing=True)
                start_ev.record()
                for _ in range(50):
                    _ = model(x)
                end_ev.record()
                torch.cuda.synchronize()
                latency_ms = round(float(start_ev.elapsed_time(end_ev)) / 50.0, 2)
                fps = round(1000.0 / latency_ms, 2) if latency_ms > 0 else None
                peak_vram_mb = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 1)
            del x
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        rows.append({
            "variant": variant,
            "gpu_device": gpu_name,
            "total_params": total_params,
            "params_m": round(total_params / 1e6, 2),
            "latency_608_ms": latency_ms,
            "fps_608": fps,
            "peak_vram_608_mb": peak_vram_mb,
        })
    return rows


def flush_ablation_outputs(
    results: List[Dict[str, Any]],
    out_base: Path,
    gdrive_sync: Optional[Path] = None,
    m2_rows: Optional[Dict[int, Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Computes summary + paired contrasts and writes CSVs cleanly to local and Google Drive."""
    summary_rows, contrast_rows = compute_ablation_summary_and_contrasts(results, m2_rows_by_seed=m2_rows)
    _write_csv(out_base / "ablation_drive_sealed_runs.csv", results)
    _write_csv(out_base / "ablation_summary_vs_m2.csv", summary_rows)
    _write_csv(out_base / "ablation_pairwise_comparisons.csv", contrast_rows)
    if gdrive_sync is not None:
        gdrive_sync.mkdir(parents=True, exist_ok=True)
        for csv_name in ("ablation_drive_sealed_runs.csv", "ablation_summary_vs_m2.csv", "ablation_pairwise_comparisons.csv"):
            src = out_base / csv_name
            if src.exists():
                (gdrive_sync / csv_name).write_bytes(src.read_bytes())
    return summary_rows, contrast_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=str, default="auto", help="Dataset root containing DRIVE (or 'auto')")
    parser.add_argument("--output-dir", type=str, default="/content/outputs/Component_Ablations", help="Local ablation output root")
    parser.add_argument(
        "--gdrive-sync",
        type=str,
        default="/content/drive/MyDrive/AMSDNet_Research/experiments/Component_Ablations",
        help="Persistent Google Drive folder for checkpoint mirroring & smart resume",
    )
    parser.add_argument(
        "--variants",
        type=str,
        nargs="+",
        default=DEFAULT_ABLATION_VARIANTS,
        choices=list(ABLATION_VARIANT_CONFIGS.keys()) + ["M2_plus_fsf_grm_no_mhca"],
        help="Ablation variants to run under the sealed DRIVE 3-way protocol",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=CANONICAL_DRIVE_SEEDS_10, help="Random seeds (default: all 10 canonical DRIVE seeds)")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs (canonical=100)")
    parser.add_argument("--crop-size", type=int, default=384, help="Training crop size (canonical=384)")
    parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    parser.add_argument("--profile-only", action="store_true", help="Profile parameters/latency without training")
    parser.add_argument("--dry-run", action="store_true", help="Validate configs, DRIVE 16/4/20 split, and exit")
    args = parser.parse_args()

    out_base = Path(args.output_dir)
    out_base.mkdir(parents=True, exist_ok=True)

    if args.profile_only:
        prof_rows = profile_ablation_models(args.variants, args.device if args.device != "cuda" else ("cuda" if __import__("torch").cuda.is_available() else "cpu"))
        print(json.dumps(prof_rows, indent=2))
        return

    import math
    import torch
    import scripts.run_multidataset_benchmark as bm
    from src.data.dataset import RetinalVesselDataset, resolve_data_dir

    # Register ablation configs in bm.MODEL_CONFIGS in-process only (file on disk stays untouched)
    for key, spec in ABLATION_VARIANT_CONFIGS.items():
        bm.MODEL_CONFIGS[key] = spec

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    resolved_root = resolve_data_dir(args.data_root if args.data_root != "auto" else None, dataset_name="DRIVE")
    if not resolved_root.exists():
        raise FileNotFoundError(f"DRIVE dataset directory not found: {resolved_root}")

    profile = bm.DATASET_PROFILES["DRIVE"]
    tmp_ds = RetinalVesselDataset(
        data_root=str(resolved_root),
        dataset_name="DRIVE",
        split=profile["train_split"],
        crop_size=args.crop_size,
        val_ratio=0.0,
        patches_per_image=profile["patches_per_image"],
        require_fov=False,
    )
    eff_train_len = max(1, (len(tmp_ds.samples) - 4) * profile["patches_per_image"])
    updates_per_epoch = math.ceil(math.ceil(eff_train_len / profile["batch_size"]) / profile["accum_steps"])
    target_updates = updates_per_epoch * args.epochs
    del tmp_ds

    print(f"[ABLATION] DRIVE root={resolved_root} | device={device} | variants={args.variants} | seeds={args.seeds} | target_updates={target_updates}")
    if args.dry_run:
        prof_rows = profile_ablation_models(args.variants, str(device))
        print("[DRY-RUN] Variant parameter & latency contract:")
        print(json.dumps(prof_rows, indent=2))
        return

    gdrive_sync = Path(args.gdrive_sync) if args.gdrive_sync else None
    if gdrive_sync is not None:
        gdrive_sync.mkdir(parents=True, exist_ok=True)
    search_dirs = [d for d in (gdrive_sync, out_base) if d is not None]
    m2_rows = load_canonical_m2_drive_rows() if CANONICAL_M2_DRIVE_CSV.exists() else {}

    # Save hardware profiling table up front so GPU metrics are always preserved alongside accuracy
    prof_targets = list(args.variants)
    if "M2_plus_fsf_grm_no_mhca" not in prof_targets:
        prof_targets.append("M2_plus_fsf_grm_no_mhca")
    prof_rows = profile_ablation_models(prof_targets, str(device))
    prof_json = json.dumps(prof_rows, indent=2) + "\n"
    (out_base / "ablation_hardware_profile.json").write_text(prof_json, encoding="utf-8")
    if gdrive_sync is not None:
        (gdrive_sync / "ablation_hardware_profile.json").write_text(prof_json, encoding="utf-8")

    results: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    contrast_rows: List[Dict[str, Any]] = []

    for variant in args.variants:
        for seed in args.seeds:
            resumed = _check_existing_ablation_run(search_dirs, variant, seed, target_updates)
            if resumed is not None:
                print(f"[SMART RESUME] Found completed run for {variant} seed={seed} (F1@tau*={resumed['f1_tau']:.4f})")
                results.append(resumed)
            else:
                res = bm.run_single_experiment(
                    dataset_name="DRIVE",
                    variant_name=variant,
                    seed=seed,
                    data_root=resolved_root,
                    output_base=out_base,
                    gdrive_sync=gdrive_sync,
                    device=device,
                    epochs=args.epochs,
                    crop_size=args.crop_size,
                    inner_val_count=4,
                )
                results.append(res)
            summary_rows, contrast_rows = flush_ablation_outputs(results, out_base, gdrive_sync=gdrive_sync, m2_rows=m2_rows)

    print("\n=== COMPONENT ABLATION SUMMARY (DRIVE 3-WAY SEALED TEST) ===")
    print(json.dumps(summary_rows, indent=2))
    print("\n=== PAIRED CONTRASTS VS CANONICAL M2 LITE ===")
    print(json.dumps(contrast_rows, indent=2))


if __name__ == "__main__":
    main()
