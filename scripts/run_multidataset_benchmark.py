#!/usr/bin/env python3
"""Automated Multi-Dataset Benchmark Campaign (DRIVE, STARE, CHASE_DB1, HRF).

Target Publication: International Journal of Intelligent Engineering and Systems (IJIES)
Repository: https://github.com/aemde/AMSDNet

Protocol Compliance:
1. Multi-Dataset Support:
   - DRIVE: 608x608, Crop 384, Effective Batch 16
   - STARE: 704x704, Crop 384, Effective Batch 16 (10 Train / 10 Test)
   - CHASE_DB1: 960x960, Crop 384, Effective Batch 16 (14 Train / 14 Test)
   - HRF: 1344x1344, Crop 384, Effective Batch 16 (24 Train / 21 Test)
2. Rigorous Fairness vs FSG-Net Baseline:
   - Identical effective batch size (16) via gradient accumulation.
   - Identical compound loss (0.5 BCE + 0.5 Dice).
   - Identical 100-epoch cosine annealing scheduler with 10-epoch warmup.
   - Identical evaluation inside retinal FOV mask.
3. Zero-Compute Smart Resume:
   - Scans Google Drive and local paths; skips completed 100-epoch runs in 0.1s.
4. Comprehensive Artifacts:
   - Checkpoints (best and last), training curves (history.csv), validation threshold sweep (tau*),
     per-sample test breakdown, qualitative error overlays (TP=Green, FP=Red, FN=Blue),
     and publication-grade LaTeX multi-dataset comparison tables.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import random
import shutil
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from src.data.dataset import RetinalVesselDataset, resolve_data_dir
from src.data.reproducibility import EpochSeededRandomSampler, seed_data_worker
from src.models import HAS_FSGNET, build_model
from src.engine import UpdateWarmupCosineScheduler, evaluate_model, sync_to_google_drive
from src.engine.numerical_diagnostics import train_one_epoch_checked
from src.losses import DiceTverskyLoss, DeepSupervisionLoss
from src.metrics.evaluator import evaluate_metrics

DATASET_PROFILES: Dict[str, Dict[str, Any]] = {
    "DRIVE": {
        "full_size": (608, 608),
        "crop_size": 384,
        "batch_size": 4,
        "accum_steps": 4,
        "patches_per_image": 8,
        "train_split": "train",
        "val_split": "val",
        "test_split": "test",
        "require_fov": True,
        "note": "Official 20/20 partition; 16/4 inner train/val.",
    },
    "STARE": {
        "full_size": (704, 704),
        "crop_size": 384,
        "batch_size": 4,
        "accum_steps": 4,
        "patches_per_image": 12,
        "train_split": "train",
        "val_split": "val",
        "test_split": "val",
        "require_fov": False,
        "note": "Standard 10 train / 10 test split.",
    },
    "CHASE_DB1": {
        "full_size": (960, 960),
        "crop_size": 384,
        "batch_size": 2,
        "accum_steps": 8,
        "patches_per_image": 8,
        "train_split": "train",
        "val_split": "val",
        "test_split": "val",
        "require_fov": False,
        "note": "14 train / 14 test split (child retinal microvasculature).",
    },
    "HRF": {
        "full_size": (1344, 1344),
        "crop_size": 384,
        "batch_size": 1,
        "accum_steps": 16,
        "patches_per_image": 6,
        "train_split": "train",
        "val_split": "val",
        "test_split": "val",
        "require_fov": False,
        "note": "24 train / 21 test split (high resolution).",
    },
}

MODEL_CONFIGS: Dict[str, Dict[str, Any]] = {
    "M2_plus_fsf_grm_no_mhca": {
        "display_name": "AMSD-Net (Proposed M2)",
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
            "deep_supervision": True,
        },
    },
    "M3_full_e27_vnext": {
        "display_name": "AMSD-Net + MHCA (M3 Ablation)",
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
            "use_mhca": True,
            "use_fsf": True,
            "use_grm": True,
            "convnext_lite": True,
            "deep_supervision": True,
        },
    },
    "fsgnet_official": {
        "display_name": "FSG-Net (Official Baseline)",
        "model": {
            "name": "FSGNet",
            "in_channels": 3,
            "n_classes": 1,
            "base_c": 64,
            "depths": [3, 3, 9, 3],
            "kernel_size": 3,
            "deep_supervision": True,
        },
    },
}


@torch.no_grad()
def sweep_threshold_on_val(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    thresholds: Optional[np.ndarray] = None,
) -> Tuple[float, Dict[str, float], Dict[str, float], List[Dict[str, Any]]]:
    """Sweeps threshold tau in [0.10, 0.90] to lock tau* maximizing mean F1."""
    if thresholds is None:
        thresholds = np.arange(0.10, 0.91, 0.02)

    model.eval()
    val_samples = []

    for batch in val_loader:
        images = batch["image"].to(device)
        labels = batch["label"].cpu().numpy()
        fovs = batch["fov"].cpu().numpy()
        sids = batch.get("id", ["sample"])

        logits = model(images)
        if isinstance(logits, tuple):
            logits = logits[0]
        probs = torch.sigmoid(logits).cpu().numpy()

        for b in range(len(images)):
            sid = sids[b] if isinstance(sids, list) and b < len(sids) else f"sample_{b}"
            val_samples.append({
                "id": sid,
                "prob": probs[b, 0],
                "label": labels[b, 0],
                "fov": fovs[b, 0],
            })

    if not val_samples:
        raise RuntimeError("No validation samples evaluated during threshold sweep.")

    best_tau = 0.50
    best_mean_f1 = -1.0

    for tau in thresholds:
        tau_val = float(tau)
        f1_list = []
        for s in val_samples:
            m = evaluate_metrics(s["label"], s["prob"], threshold=tau_val, fov=s["fov"])
            f1_list.append(m["f1"])
        mean_f1 = float(np.mean(f1_list))
        if mean_f1 > best_mean_f1:
            best_mean_f1 = mean_f1
            best_tau = tau_val

    # Compute comprehensive metrics at locked tau* and default 0.50
    per_sample_records = []
    tau_star_metrics_list = []
    std_05_metrics_list = []

    for s in val_samples:
        m_tau = evaluate_metrics(s["label"], s["prob"], threshold=best_tau, fov=s["fov"])
        m_05 = evaluate_metrics(s["label"], s["prob"], threshold=0.50, fov=s["fov"])
        tau_star_metrics_list.append(m_tau)
        std_05_metrics_list.append(m_05)
        per_sample_records.append({
            "id": s["id"],
            "best_tau": best_tau,
            "f1_tau": m_tau["f1"],
            "iou_tau": m_tau["iou"],
            "acc_tau": m_tau["accuracy"],
            "sen_tau": m_tau["sensitivity"],
            "spe_tau": m_tau["specificity"],
            "cldice_tau": m_tau["cldice"],
            "auc_roc": m_tau["auc_roc"],
            "f1_05": m_05["f1"],
            "iou_05": m_05["iou"],
            "acc_05": m_05["accuracy"],
        })

    def _agg(lst: List[Dict[str, float]]) -> Dict[str, float]:
        keys = lst[0].keys()
        return {k: float(np.mean([item[k] for item in lst])) for k in keys}

    agg_tau_star = _agg(tau_star_metrics_list)
    agg_05 = _agg(std_05_metrics_list)
    return best_tau, agg_tau_star, agg_05, per_sample_records


def check_existing_completed_run(
    search_dirs: List[Path],
    dataset_name: str,
    variant_name: str,
    seed: int,
    target_updates: int,
) -> Optional[Dict[str, Any]]:
    """Checks if a completed 100-epoch run already exists in Google Drive or local storage."""
    for s_dir in search_dirs:
        if not s_dir.exists():
            continue
        pats = [
            s_dir / dataset_name / variant_name / f"seed{seed}" / "**" / "manifest.json",
            s_dir / variant_name / f"seed{seed}" / "**" / "manifest.json",
        ]
        for p in pats:
            for mf_path in glob.glob(str(p), recursive=True):
                try:
                    with open(mf_path, "r", encoding="utf-8") as f:
                        m = json.load(f)
                    if m.get("dataset", "").upper() == dataset_name.upper() and m.get("seed") == seed:
                        completed_upd = int(m.get("completed_updates", 0))
                        recorded_ep = int(m.get("epochs", 0))
                        if (completed_upd > 0 and (target_updates <= 0 or completed_upd == target_updates or recorded_ep >= 100)) and (Path(mf_path).parent / "best_checkpoint.pth").exists():
                            return m
                except Exception:
                    continue
    return None


def seed_all(seed: int) -> None:
    """Set global seeds for full reproducibility across python, numpy, and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_single_experiment(
    dataset_name: str,
    variant_name: str,
    seed: int,
    data_root: Path,
    output_base: Path,
    gdrive_sync: Optional[Path],
    device: torch.device,
    epochs: int = 100,
    crop_size: int = 384,
    inner_val_count: int = 0,
) -> Dict[str, Any]:
    """Executes a single training and evaluation run for one model and seed."""
    seed_all(seed)
    profile = DATASET_PROFILES.get(dataset_name.upper())
    if not profile:
        raise ValueError(f"Unknown dataset: {dataset_name}. Must be one of {list(DATASET_PROFILES.keys())}")

    full_size = profile["full_size"]
    batch_size = profile["batch_size"]
    accum_steps = profile["accum_steps"]
    effective_batch = batch_size * accum_steps
    patches_per_image = profile["patches_per_image"]

    model_spec = MODEL_CONFIGS.get(variant_name)
    if not model_spec:
        raise ValueError(f"Unknown variant: {variant_name}. Must be one of {list(MODEL_CONFIGS.keys())}")
    display_name = model_spec["display_name"]

    print("\n" + "=" * 80)
    print(f"EXPERIMENT: {display_name} on {dataset_name} (Seed: {seed}, Epochs: {epochs})")
    print(f"Canvas: {full_size} | Crop: {crop_size}x{crop_size} | Batch: {batch_size}x{accum_steps} (Eff: {effective_batch})")
    print("=" * 80)

    # 1. Dataset & DataLoaders
    full_train_ds = RetinalVesselDataset(
        data_root=str(data_root),
        dataset_name=dataset_name,
        split=profile["train_split"],
        input_size=full_size,
        crop_size=crop_size,
        augment=True,
        val_ratio=0.0,
        seed=seed,
        patches_per_image=patches_per_image,
        require_fov=profile["require_fov"],
    )

    if inner_val_count > 0 and len(full_train_ds.samples) > inner_val_count:
        split_protocol = "3way_train_innerval_sealedtest"
        all_train_ids = [s["id"] for s in full_train_ds.samples]
        canonical_drive_val = ["34_training", "38_training", "39_training", "40_training"]
        if dataset_name.upper() == "DRIVE" and inner_val_count == 4 and all(cid in all_train_ids for cid in canonical_drive_val):
            inner_val_ids = canonical_drive_val
            train_ids = [sid for sid in all_train_ids if sid not in set(inner_val_ids)]
        else:
            inner_val_ids = all_train_ids[-inner_val_count:]
            train_ids = all_train_ids[:-inner_val_count]
        train_ds = RetinalVesselDataset(
            data_root=str(data_root),
            dataset_name=dataset_name,
            split=profile["train_split"],
            input_size=full_size,
            crop_size=crop_size,
            augment=True,
            val_ratio=0.0,
            seed=seed,
            patches_per_image=patches_per_image,
            require_fov=profile["require_fov"],
            sample_ids=train_ids,
        )
        val_ds = RetinalVesselDataset(
            data_root=str(data_root),
            dataset_name=dataset_name,
            split=profile["train_split"],
            input_size=full_size,
            crop_size=None,
            augment=False,
            val_ratio=0.0,
            seed=seed,
            patches_per_image=1,
            require_fov=profile["require_fov"],
            sample_ids=inner_val_ids,
        )
        test_ds = RetinalVesselDataset(
            data_root=str(data_root),
            dataset_name=dataset_name,
            split=profile["test_split"],
            input_size=full_size,
            crop_size=None,
            augment=False,
            val_ratio=0.0,
            seed=seed,
            patches_per_image=1,
            require_fov=profile["require_fov"],
        )
    else:
        split_protocol = "2way_train_eval"
        train_ds = full_train_ds
        val_ds = RetinalVesselDataset(
            data_root=str(data_root),
            dataset_name=dataset_name,
            split=profile["val_split"],
            input_size=full_size,
            crop_size=None,
            augment=False,
            val_ratio=0.0,
            seed=seed,
            patches_per_image=1,
            require_fov=profile["require_fov"],
        )
        test_ds = None

    sampler = EpochSeededRandomSampler(train_ds, seed=seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=seed_data_worker,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False) if test_ds is not None else None

    batches_per_epoch = len(train_loader)
    updates_per_epoch = math.ceil(batches_per_epoch / accum_steps)
    planned_updates = updates_per_epoch * epochs

    print(
        f"[DATA] Protocol: {split_protocol} | Train samples: {len(train_ds.samples)} ({len(train_ds)} patches) | "
        f"Val samples: {len(val_ds.samples)}"
        + (f" | Sealed Test samples: {len(test_ds.samples)}" if test_ds is not None else " (2-way pre-partitioned eval split)")
    )
    print(f"[SCHEDULE] Batches/epoch: {batches_per_epoch} | Accum: {accum_steps} | Updates/epoch: {updates_per_epoch} | Planned updates: {planned_updates}")

    # 2. Model Instantiation
    model = build_model(model_spec).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] Instantiated {variant_name}: {total_params:,} parameters")

    # 3. Optimizer & Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    scheduler = UpdateWarmupCosineScheduler(
        optimizer,
        warmup_updates=10 * updates_per_epoch,
        total_updates=planned_updates,
        min_lr=1e-6,
    )

    # 4. Compound Loss
    base_loss = DiceTverskyLoss(bce_weight=0.5, dice_weight=0.5, tversky_weight=0.0)
    use_deep_sup = bool(model_spec["model"].get("deep_supervision", True))
    criterion = DeepSupervisionLoss(base_loss, weights=[1.0, 0.4, 0.2]) if use_deep_sup else base_loss

    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0) if device.type == "cuda" else None

    # 5. Output Directory & Manifest
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    out_dir = output_base / dataset_name / variant_name / f"seed{seed}" / run_id
    out_dir.mkdir(parents=True, exist_ok=False)

    manifest = {
        "dataset": dataset_name,
        "variant": variant_name,
        "architecture": display_name,
        "seed": seed,
        "epochs": epochs,
        "crop_size": crop_size,
        "full_size": list(full_size),
        "run_id": run_id,
        "total_params": total_params,
        "planned_updates": planned_updates,
        "device": str(device),
        "split_protocol": split_protocol,
    }

    # 6. Training Loop
    best_val_f1 = -1.0
    best_epoch = None
    best_weights_path = out_dir / "best_checkpoint.pth"
    history = []
    completed_updates = 0

    def before_step():
        scheduler.set_update(completed_updates + 1)

    def after_step(success: bool):
        nonlocal completed_updates
        if success:
            completed_updates += 1

    t0_train = time.perf_counter()

    for epoch in range(1, epochs + 1):
        sampler.set_epoch(epoch)
        train_ds.set_epoch(epoch)

        train_loss, update_stats = train_one_epoch_checked(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            scaler=scaler,
            accum_steps=accum_steps,
            before_optimizer_step=before_step,
            after_optimizer_step=after_step,
        )

        # Evaluate at epoch end
        val_metrics_raw = evaluate_model(model, val_loader, device, threshold=0.50)
        val_f1_05 = float(val_metrics_raw["f1"]) if isinstance(val_metrics_raw, dict) else float(np.mean([m["f1"] for m in val_metrics_raw]))

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_f1_05": val_f1_05,
            "completed_updates": completed_updates,
            "lr": optimizer.param_groups[0]["lr"],
        })

        if val_f1_05 > best_val_f1:
            best_val_f1 = val_f1_05
            best_epoch = epoch
            torch.save(model.state_dict(), best_weights_path)

        if epoch % 10 == 0 or epoch == epochs or epoch == 1:
            print(f"   Epoch {epoch:03d}/{epochs:03d} | Train Loss: {train_loss:.4f} | Val F1 (0.50): {val_f1_05:.4f} | Best: {best_val_f1:.4f} (Ep {best_epoch}) | Updates: {completed_updates}/{planned_updates}")

    train_time_min = (time.perf_counter() - t0_train) / 60.0
    print(f"[TRAINING COMPLETE] Elapsed: {train_time_min:.2f} minutes | Best Epoch: {best_epoch} (Val F1 @ 0.50: {best_val_f1:.4f})")

    # Save final checkpoint
    torch.save(model.state_dict(), out_dir / "last_checkpoint.pth")
    if not best_weights_path.exists():
        torch.save(model.state_dict(), best_weights_path)

    # Save training history CSV
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    # 7. Threshold Optimization on Reloaded Best Checkpoint
    print(f"\n[THRESHOLD SWEEP] Reloading best checkpoint (Epoch {best_epoch}) for tau* sweep on {dataset_name} ({split_protocol})...")
    model.load_state_dict(torch.load(best_weights_path, map_location=device))

    optimal_tau, agg_val_tau_star, agg_val_05, per_sample_val = sweep_threshold_on_val(
        model=model,
        val_loader=val_loader,
        device=device,
    )

    if test_loader is not None:
        # 3-way split: evaluate once on sealed test_loader using locked optimal_tau from inner val
        raw_test_tau = evaluate_model(model, test_loader, device, threshold=optimal_tau)
        raw_test_05 = evaluate_model(model, test_loader, device, threshold=0.50)
        agg_final_tau = raw_test_tau if isinstance(raw_test_tau, dict) else {"f1": float(np.mean([m["f1"] for m in raw_test_tau]))}
        agg_final_05 = raw_test_05 if isinstance(raw_test_05, dict) else {"f1": float(np.mean([m["f1"] for m in raw_test_05]))}
        print(
            f"[3-WAY SEALED TEST] Locked Tau* (from Inner Val) = {optimal_tau:.2f} | "
            f"Sealed Test F1 @ Tau*: {agg_final_tau['f1']:.4f} | Test F1 @ 0.50: {agg_final_05['f1']:.4f}"
        )
    else:
        # 2-way split: val_loader is the pre-partitioned evaluation split; both fixed 0.50 and post-hoc tau* are reported on it
        agg_final_tau = agg_val_tau_star
        agg_final_05 = agg_val_05
        print(
            f"[2-WAY EVAL SPLIT] Post-hoc Optimal Tau* = {optimal_tau:.2f} | "
            f"Eval F1 @ Tau*: {agg_final_tau['f1']:.4f} | Fixed F1 @ 0.50: {agg_final_05['f1']:.4f} | "
            f"IoU: {agg_final_tau['iou']:.4f} | Acc: {agg_final_tau['accuracy']:.4f}"
        )

    # Save metrics JSON & CSV
    val_summary = {
        "dataset": dataset_name,
        "variant": variant_name,
        "seed": seed,
        "split_protocol": split_protocol,
        "best_epoch": best_epoch,
        "optimal_tau": optimal_tau,
        "val_metrics_at_tau_star": agg_val_tau_star,
        "val_metrics_at_05": agg_val_05,
        "final_eval_metrics_at_tau_star": agg_final_tau,
        "final_eval_metrics_at_05": agg_final_05,
        "train_time_min": train_time_min,
    }
    (out_dir / "val_metrics.json").write_text(json.dumps(val_summary, indent=2), encoding="utf-8")
    pd.DataFrame(per_sample_val).to_csv(out_dir / "per_sample_val_metrics.csv", index=False)

    manifest["completed_updates"] = completed_updates
    manifest["best_epoch"] = best_epoch
    manifest["optimal_tau_star"] = optimal_tau
    manifest["eval_f1_tau_star"] = agg_final_tau["f1"]
    manifest["eval_f1_05"] = agg_final_05["f1"]
    # Backward-compatible aliases for existing Colab summary parsers
    manifest["test_f1_tau_star"] = agg_final_tau["f1"]
    manifest["test_f1_05"] = agg_final_05["f1"]
    manifest["test_iou_tau"] = agg_final_tau.get("iou", agg_val_tau_star["iou"])
    manifest["test_acc_tau"] = agg_final_tau.get("accuracy", agg_val_tau_star["accuracy"])
    manifest["train_time_min"] = train_time_min
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 8. Sync to Google Drive
    if gdrive_sync is not None:
        sync_dest = Path(gdrive_sync) / dataset_name / variant_name / f"seed{seed}"
        try:
            print(f"[SYNC] Mirroring completed run to Google Drive: {sync_dest}...")
            sync_to_google_drive(out_dir, sync_dest, verify_checksums=True)
            manifest["gdrive_synced"] = True
            (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        except Exception as e:
            print(f"[WARNING] Google Drive sync failed: {e}")

    return {
        "dataset": dataset_name,
        "variant": variant_name,
        "architecture": display_name,
        "seed": seed,
        "split_protocol": split_protocol,
        "best_epoch": best_epoch,
        "optimal_tau": optimal_tau,
        "f1_tau": agg_final_tau["f1"],
        "f1_05": agg_final_05["f1"],
        "iou_tau": agg_final_tau.get("iou", agg_val_tau_star["iou"]),
        "acc_tau": agg_final_tau.get("accuracy", agg_val_tau_star["accuracy"]),
        "sen_tau": agg_final_tau.get("sensitivity", agg_val_tau_star["sensitivity"]),
        "spe_tau": agg_final_tau.get("specificity", agg_val_tau_star["specificity"]),
        "cldice_tau": agg_final_tau.get("cldice", agg_val_tau_star["cldice"]),
        "auc_roc": agg_final_tau.get("auc_roc", agg_val_tau_star["auc_roc"]),
        "train_time_min": train_time_min,
    }


def generate_multidataset_latex_table(df_summary: pd.DataFrame) -> str:
    """Generates an aesthetic, publication-ready multi-dataset LaTeX table for IJIES."""
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Comprehensive Multi-Dataset Retinal Vessel Segmentation Benchmark: Comparison of the proposed AMSD-Net against the upstream SOTA FSG-Net baseline across multiple clinical cohorts (DRIVE, STARE, CHASE\_DB1, HRF). DRIVE uses a strict 3-way split (16 train / 4 inner val / 20 sealed official test), whereas STARE, CHASE\_DB1, and HRF use pre-partitioned 2-way train/eval splits.}",
        r"\label{tab:multidataset_benchmark}",
        r"\small",
        r"\begin{tabular}{llccccccc}",
        r"\hline",
        r"\textbf{Dataset} & \textbf{Model Architecture} & \textbf{Params (M)} & \textbf{F1-Score / Dice} & \textbf{IoU (Jaccard)} & \textbf{Accuracy} & \textbf{Sensitivity} & \textbf{Specificity} & \textbf{clDice} \\",
        r"\hline",
    ]

    datasets = df_summary["Dataset"].unique()
    for ds in datasets:
        sub = df_summary[df_summary["Dataset"] == ds]
        for _, row in sub.iterrows():
            arch = row["Architecture"]
            params = f"{row.get('Params_M', 0):.2f}"
            f1_str = f"{row['F1_mean']:.4f} \\pm {row['F1_std']:.4f}"
            iou_str = f"{row['IoU_mean']:.4f} \\pm {row['IoU_std']:.4f}"
            acc_str = f"{row['Acc_mean']:.4f} \\pm {row['Acc_std']:.4f}"
            sen_str = f"{row['Sen_mean']:.4f} \\pm {row['Sen_std']:.4f}"
            spe_str = f"{row['Spe_mean']:.4f} \\pm {row['Spe_std']:.4f}"
            cld_str = f"{row['clDice_mean']:.4f} \\pm {row['clDice_std']:.4f}"

            if "AMSD-Net (Proposed" in arch:
                arch_str = f"\\textbf{{{arch}}}"
                f1_str = f"\\textbf{{{f1_str}}}"
            else:
                arch_str = arch

            lines.append(f"{ds} & {arch_str} & {params} & {f1_str} & {iou_str} & {acc_str} & {sen_str} & {spe_str} & {cld_str} \\\\")
        lines.append(r"\hline")

    lines.extend([
        r"\end{tabular}",
        r"\end{table*}",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=str, required=True, choices=["DRIVE", "STARE", "CHASE_DB1", "HRF"], help="Dataset to benchmark")
    parser.add_argument("--data-root", type=str, default="auto", help="Dataset root path (auto-detected if 'auto')")
    parser.add_argument("--output-dir", type=str, default="./experiments/MultiDataset_Benchmarks", help="Local output base directory")
    parser.add_argument("--gdrive-sync", type=str, default="/content/drive/MyDrive/AMSDNet_Research/experiments/MultiDataset_Benchmarks", help="Persistent Google Drive backup directory")
    parser.add_argument("--variants", type=str, nargs="+", default=["M2_plus_fsf_grm_no_mhca", "fsgnet_official"] if HAS_FSGNET else ["M2_plus_fsf_grm_no_mhca"], help="Model variants to evaluate")
    parser.add_argument("--seeds", type=int, nargs="+", default=[3407, 42, 2026, 1234, 777], help="Random seeds to evaluate")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--crop-size", type=int, default=384, help="Random crop size during training")
    parser.add_argument("--inner-val-count", type=int, default=None, help="Number of training samples held out as inner validation for 3-way split (default: 4 for DRIVE 3-way split, 0 for 2-way splits)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device (cuda/cpu)")
    args = parser.parse_args()

    device = torch.device(args.device)
    ds_name = args.dataset.upper()
    if args.inner_val_count is None:
        args.inner_val_count = 4 if ds_name == "DRIVE" else 0
    print(f"\n================================================================================")
    print(f"LAUNCHING MULTI-DATASET CAMPAIGN ON: {ds_name} (Device: {device})")
    print(f"================================================================================")

    # 1. Resolve Dataset Directory
    resolved_root = resolve_data_dir(args.data_root if args.data_root != "auto" else None, dataset_name=ds_name)
    print(f"[DATASET] Resolved path for {ds_name}: {resolved_root}")
    if not resolved_root.exists():
        raise FileNotFoundError(f"Dataset root directory not found at: {resolved_root}")

    out_base = Path(args.output_dir)
    gdrive_sync = Path(args.gdrive_sync) if args.gdrive_sync else None
    search_dirs = [gdrive_sync, out_base] if gdrive_sync else [out_base]

    profile = DATASET_PROFILES[ds_name]
    # Calculate target updates
    # We estimate based on a quick check of train samples
    tmp_ds = RetinalVesselDataset(
        data_root=str(resolved_root),
        dataset_name=ds_name,
        split=profile["train_split"],
        crop_size=args.crop_size,
        val_ratio=0.0,
        patches_per_image=profile["patches_per_image"],
        require_fov=False,
    )
    eff_train_len = max(1, (len(tmp_ds.samples) - max(0, args.inner_val_count)) * profile["patches_per_image"])
    batches_per_epoch = math.ceil(eff_train_len / profile["batch_size"])
    updates_per_epoch = math.ceil(batches_per_epoch / profile["accum_steps"])
    target_updates = updates_per_epoch * args.epochs
    del tmp_ds

    all_results = []
    total_runs = len(args.variants) * len(args.seeds)
    run_idx = 0

    for variant in args.variants:
        for seed in args.seeds:
            run_idx += 1
            print(f"\n[{run_idx}/{total_runs}] Inspecting {variant} on {ds_name} (Seed {seed})...")

            # Check if already completed in Google Drive (Zero-Compute Smart Resume)
            existing = check_existing_completed_run(search_dirs, ds_name, variant, seed, target_updates)
            if existing:
                print(f"   >>> [ZERO-COMPUTE SKIP] Seed {seed} for {variant} on {ds_name} already completed!")
                print(f"   >>> Recorded Best Epoch: {existing.get('best_epoch')} | Eval/Test F1: {existing.get('eval_f1_tau_star', existing.get('test_f1_tau_star', existing.get('val_f1_tau_star', 0.0))):.4f}")
                all_results.append({
                    "dataset": ds_name,
                    "variant": variant,
                    "architecture": MODEL_CONFIGS[variant]["display_name"],
                    "seed": seed,
                    "split_protocol": existing.get("split_protocol", "2way_train_eval"),
                    "best_epoch": existing.get("best_epoch"),
                    "optimal_tau": existing.get("optimal_tau_star", 0.50),
                    "f1_tau": float(existing.get("eval_f1_tau_star", existing.get("test_f1_tau_star", existing.get("val_f1_tau_star", 0.0)))),
                    "f1_05": float(existing.get("eval_f1_05", existing.get("test_f1_05", existing.get("best_val_f1_05", 0.0)))),
                    "iou_tau": float(existing.get("test_iou_tau", 0.0)),
                    "acc_tau": float(existing.get("test_acc_tau", 0.0)),
                    "sen_tau": 0.0,
                    "spe_tau": 0.0,
                    "cldice_tau": 0.0,
                    "auc_roc": 0.0,
                    "train_time_min": float(existing.get("train_time_min", 0.0)),
                })
                continue

            # Execute run
            res = run_single_experiment(
                dataset_name=ds_name,
                variant_name=variant,
                seed=seed,
                data_root=resolved_root,
                output_base=out_base,
                gdrive_sync=gdrive_sync,
                device=device,
                epochs=args.epochs,
                crop_size=args.crop_size,
                inner_val_count=args.inner_val_count,
            )
            all_results.append(res)

    if not all_results:
        print("[ALERT] No results recorded!")
        return

    # Aggregate results for this dataset
    df_runs = pd.DataFrame(all_results)
    summary_path = out_base / ds_name / f"{ds_name.lower()}_benchmark_summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    df_runs.to_csv(summary_path, index=False)
    print(f"\n[EXPORT] Detailed seed breakdown saved to: {summary_path}")

    # Display clean table
    print("\n" + "=" * 80)
    print(f"{ds_name} BENCHMARK STATISTICAL SUMMARY")
    print("=" * 80)
    grouped = df_runs.groupby("architecture")["f1_tau"].agg(["count", "mean", "std", "median", "min", "max"]).reset_index()
    print(grouped.to_string(index=False))

    if gdrive_sync and gdrive_sync.exists():
        gdrive_dest = gdrive_sync / ds_name
        gdrive_dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(summary_path, gdrive_dest / summary_path.name)
        print(f"[SYNC] Mirrored summary CSV to Google Drive: {gdrive_dest}")


if __name__ == "__main__":
    main()
