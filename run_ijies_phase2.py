#!/usr/bin/env python3
"""IJIES Resubmission Phase 2 Runner: Controlled E27-vNext & Ablation Campaign.

Features & Guarantees:
1. Real Canonical DRIVE Dataset:
   - 16 Train / 4 Inner Val partitioned from official training cohort (IDs 21–40).
   - 8 crops/image * 16 images = 128 patches/epoch.
   - Batch 4, Grad Accum 4 -> Exactly 8 optimizer updates/epoch -> 800 updates in 100 epochs.
2. Leak-Free Evaluation & Sealed Test Isolation:
   - Best checkpoint selection strictly based on mean F1 across ALL 4 inner validation images inside FOV.
   - Threshold tau* swept in [0.10, 0.90] strictly on inner validation using RELOADED best checkpoint.
   - Official DRIVE test set (01–20) is strictly sealed during smoke, diagnostic, and pilot runs.
   - Test set is only evaluated if --evaluate-sealed-test is explicitly invoked after locking tau*.
3. Exact UpdateWarmupCosineScheduler:
   - Stepped per optimizer update from the YAML config.
4. Numerical Stability & Diagnostics:
   - Evaluated using train_one_epoch_checked (FP32 compound loss, fail-fast on NaN/Inf, zero skipped AMP updates).
5. Comprehensive Reporting:
   - Unique run ID, manifest.json, config.yaml, history.csv, val_metrics.json, checkpoint.
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import yaml

# Add workspace root to sys.path
WORKSPACE_ROOT = Path(__file__).resolve().parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from src.data.dataset import RetinalVesselDataset, resolve_data_dir
from src.data.reproducibility import EpochSeededRandomSampler, seed_data_worker, training_schedule_sha256
from src.models import build_model
from src.engine import UpdateWarmupCosineScheduler, evaluate_model, sync_to_google_drive
from src.engine.numerical_diagnostics import train_one_epoch_checked
from src.losses import DiceTverskyLoss, DeepSupervisionLoss
from src.metrics.evaluator import evaluate_metrics


# -----------------------------------------------------------------------------
# Synthetic Dataset (ONLY allowed in --synthetic-smoke for offline test suite)
# -----------------------------------------------------------------------------
class MockRetinaDataset(Dataset):
    """Mock dataset producing RetinalVesselDataset dictionary format for offline testing."""
    def __init__(self, num_samples: int = 16, patches_per_image: int = 8, img_size: int = 288, is_train: bool = True):
        self.num_samples = num_samples
        self.patches_per_image = patches_per_image if is_train else 1
        self.img_size = img_size
        self.is_train = is_train
        self.epoch = 1
        self.samples = [{"id": f"{21 + i}_training"} for i in range(num_samples)]

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return self.num_samples * self.patches_per_image

    def __getitem__(self, idx: int):
        torch.manual_seed(2000 + idx + self.epoch * 1000)
        img = torch.rand(3, self.img_size, self.img_size)
        lbl = (torch.rand(1, self.img_size, self.img_size) > 0.85).float()
        fov = torch.ones(1, self.img_size, self.img_size).bool()
        sid = self.samples[idx % self.num_samples]["id"]
        return {"image": img, "label": lbl, "fov": fov, "id": sid}


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


# -----------------------------------------------------------------------------
# Profiling Helper
# -----------------------------------------------------------------------------
@torch.inference_mode()
def profile_model(model: nn.Module, device: torch.device, full_size=(1, 3, 608, 608), patch_size=(1, 3, 288, 288)) -> Dict[str, Union[int, float, None]]:
    """Profiles Parameters, GFLOPs, Latency (ms), and Peak VRAM (MB) in isolated inference mode."""
    model.eval()
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    gflops_288: Optional[float] = None
    gflops_608: Optional[float] = None
    try:
        from torch.utils.flop_counter import FlopCounterMode
        x_patch = torch.randn(*patch_size, device=device)
        with FlopCounterMode(display=False) as fcm_patch:
            _ = model(x_patch)
        gflops_288 = float(fcm_patch.get_total_flops() / 1e9)
        del x_patch
        if device.type == "cuda":
            torch.cuda.empty_cache()

        x_full = torch.randn(*full_size, device=device)
        with FlopCounterMode(display=False) as fcm_full:
            _ = model(x_full)
        gflops_608 = float(fcm_full.get_total_flops() / 1e9)
        del x_full
        if device.type == "cuda":
            torch.cuda.empty_cache()
    except Exception as e:
        print(f"[Warning] FlopCounterMode profiling unavailable or failed: {e}")

    # Latency and VRAM measurement
    latency_ms = 0.0
    peak_vram_mb = 0.0
    try:
        x = torch.randn(*full_size, device=device)
        if device.type == "cuda":
            for _ in range(5):
                _ = model(x)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            iters = 10
            for _ in range(iters):
                _ = model(x)
            torch.cuda.synchronize()
            latency_ms = ((time.perf_counter() - start) / iters) * 1000.0
            peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        else:
            # On CPU, avoid multi-pass on full 608 canvas to prevent long stalls
            start = time.perf_counter()
            _ = model(x)
            latency_ms = (time.perf_counter() - start) * 1000.0
            peak_vram_mb = 0.0
        del x
    except Exception as e:
        print(f"[Warning] Latency profiling failed: {e}")

    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "gflops_288": gflops_288,
        "gflops_608": gflops_608,
        "latency_full_ms": latency_ms,
        "peak_vram_mb": peak_vram_mb,
    }


def init_paired_models(m2: nn.Module, m3: nn.Module) -> Tuple[int, int, int]:
    """Synchronizes all common weights from M2 to M3 for strictly paired initialization.

    Guarantees:
    - Exactly 100% of common state tensors (encoder, FSF, GRM gating/res, decoders, heads)
      start from identical initial values.
    - The ONLY parameters in M3 that differ from M2 are the internal MHCA cross-attention heads.
    - All MHCA parameters in M3 are verified to be finite.
    - Eliminates random weight initialization variance as a confounding factor in M2 vs M3.
    """
    s2, s3 = m2.state_dict(), m3.state_dict()
    with torch.no_grad():
        for k in s2:
            if k in s3 and s2[k].shape == s3[k].shape:
                s3[k].copy_(s2[k])
    m3.load_state_dict(s3)

    s2, s3 = m2.state_dict(), m3.state_dict()
    common = [k for k in s2 if k in s3 and s2[k].shape == s3[k].shape]
    identical = [k for k in common if torch.equal(s2[k], s3[k])]
    differ = [k for k in common if not torch.equal(s2[k], s3[k])]
    ca_keys = [k for k in s3 if ".ca." in k or "mhca" in k]
    for k in ca_keys:
        assert torch.isfinite(s3[k]).all(), f"Non-finite weights in cross-attention key: {k}"
    return len(common), len(identical), len(differ)


# -----------------------------------------------------------------------------
# Threshold Optimization Sweep on Reloaded Best Checkpoint
# -----------------------------------------------------------------------------
@torch.no_grad()
def sweep_threshold_on_validation(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    thresholds: Optional[np.ndarray] = None,
) -> Tuple[float, Dict[str, float], Dict[str, float], List[Dict[str, Union[str, float]]]]:
    """Evaluates ALL validation images, sweeps tau in [0.10, 0.90], and locks tau*."""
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

    # Sweep thresholds to find tau* maximizing mean F1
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
            best_tau = round(tau_val, 2)

    # Compute full clinical metrics at locked tau* and standard tau=0.50
    per_sample_records = []
    metrics_at_tau_star = []
    metrics_at_05 = []

    for s in val_samples:
        m_tau = evaluate_metrics(s["label"], s["prob"], threshold=best_tau, fov=s["fov"])
        m_05 = evaluate_metrics(s["label"], s["prob"], threshold=0.50, fov=s["fov"])
        metrics_at_tau_star.append(m_tau)
        metrics_at_05.append(m_05)

        rec = {"sample_id": s["id"], "optimal_tau": best_tau}
        for k, v in m_tau.items():
            rec[f"{k}_tau_star"] = v
        for k, v in m_05.items():
            rec[f"{k}_05"] = v
        per_sample_records.append(rec)

    # Compute aggregate means
    agg_tau_star = {k: float(np.mean([m[k] for m in metrics_at_tau_star])) for k in metrics_at_tau_star[0]}
    agg_05 = {k: float(np.mean([m[k] for m in metrics_at_05])) for k in metrics_at_05[0]}

    return best_tau, agg_tau_star, agg_05, per_sample_records


# -----------------------------------------------------------------------------
# Variant Training & Evaluation Pipeline
# -----------------------------------------------------------------------------
def run_variant_experiment(
    variant_name: str,
    variant_model_cfg: dict,
    cfg: dict,
    mode: str,
    seed: int,
    epochs: int,
    device: torch.device,
    data_root: Optional[Union[str, Path]],
    output_base: Path,
    use_synthetic: bool = False,
    evaluate_sealed_test: bool = False,
    gdrive_sync: Optional[Path] = None,
    pre_initialized_model: Optional[nn.Module] = None,
) -> Dict[str, Union[str, float, int]]:
    """Executes training, validation, threshold tuning, and optional sealed test evaluation for one variant."""
    print(f"\n{'='*70}")
    print(f"EXPERIMENT VARIANT: {variant_name} (Mode: {mode}, Epochs: {epochs}, Seed: {seed})")
    print(f"{'='*70}")

    # Integrity check: sealed official test set cannot be evaluated in exploratory modes
    if evaluate_sealed_test and mode in ("smoke", "diagnostic", "pilot"):
        raise ValueError(
            f"CRITICAL RESEARCH INTEGRITY VIOLATION: --evaluate-sealed-test is strictly forbidden in '{mode}' mode. "
            f"The Official DRIVE Test Set (images 01-20) can ONLY be evaluated in 'final_test' mode to prevent "
            f"exploratory data peeking and preserve benchmark integrity."
        )

    seed_all(seed)

    train_cfg = cfg.get("training", {})
    sched_cfg = cfg.get("scheduler", {})
    loss_cfg = cfg.get("loss", {})
    opt_cfg = cfg.get("optimizer", {})
    data_cfg = cfg.get("data", {})

    batch_size = int(train_cfg.get("batch_size", 4))
    accum_steps = int(train_cfg.get("grad_accum_steps", 4))
    ppi = int(train_cfg.get("patches_per_image", 8))
    crop_size = int(data_cfg.get("crop_size", [288, 288])[0] if isinstance(data_cfg.get("crop_size"), list) else data_cfg.get("crop_size", 288))
    full_size = tuple(data_cfg.get("full_size", [608, 608]))

    # Setup datasets
    if use_synthetic:
        if mode in ("pilot", "diagnostic"):
            raise ValueError(
                f"Synthetic dataset is strictly forbidden in {mode} mode! "
                "Real DRIVE dataset is required for scientific validity."
            )
        print(f"[DATA] Initializing MockRetinaDataset for offline {mode} verification...")
        ds_train = MockRetinaDataset(num_samples=16, patches_per_image=ppi, img_size=crop_size, is_train=True)
        ds_val = MockRetinaDataset(num_samples=4, patches_per_image=1, img_size=crop_size, is_train=False)
        train_sampler = None
        train_loader = DataLoader(ds_train, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(ds_val, batch_size=1, shuffle=False)
        schedule_fingerprint = "mock_synthetic_fingerprint"
        train_ids = [s["id"] for s in ds_train.samples]
        val_ids = [s["id"] for s in ds_val.samples]
    else:
        resolved_root = resolve_data_dir(str(data_root) if data_root else None, dataset_name="DRIVE")
        print(f"[DATA] Canonical DRIVE root resolved: {resolved_root}")
        if not resolved_root.exists():
            raise FileNotFoundError(
                f"Canonical DRIVE dataset not found at {resolved_root}. "
                "Please verify path or sync from Google Drive."
            )

        # Parse pre-registered 16/4 split
        train_ids_cfg = data_cfg.get("train_image_ids", [21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 35, 36, 37])
        val_ids_cfg = data_cfg.get("val_image_ids", [34, 38, 39, 40])
        train_ids = sorted({int(x) for x in train_ids_cfg})
        val_ids = sorted({int(x) for x in val_ids_cfg})

        assert len(train_ids) == 16, f"Expected 16 training IDs, got {len(train_ids)}"
        assert len(val_ids) == 4, f"Expected 4 validation IDs, got {len(val_ids)}"
        assert set(train_ids).isdisjoint(set(val_ids)), "Train and Val IDs must be disjoint"
        assert (set(train_ids) | set(val_ids)) == set(range(21, 41)), "Cohort must cover official DRIVE training 21..40"

        # Instantiate full training cohort (21..40)
        ds_train_all = RetinalVesselDataset(
            data_root=str(resolved_root),
            dataset_name="DRIVE",
            split="train",
            input_size=full_size,
            crop_size=crop_size,
            augment=True,
            seed=seed,
            patches_per_image=ppi,
            require_fov=True,
            deterministic_sampling=True,
            data_seed=seed,
        )
        ds_val_all = RetinalVesselDataset(
            data_root=str(resolved_root),
            dataset_name="DRIVE",
            split="val",
            input_size=full_size,
            crop_size=None,
            augment=False,
            seed=seed,
            patches_per_image=1,
            require_fov=True,
            deterministic_sampling=False,
            data_seed=seed,
        )

        # Filter strictly to the 16 train / 4 inner val IDs
        def _get_id_num(s):
            name = s["id"].split("_")[0]
            return int("".join(ch for ch in name if ch.isdigit()))

        all_samples = {str(_get_id_num(s)): s for s in (ds_train_all.samples + ds_val_all.samples)}
        ds_train = copy.copy(ds_train_all)
        ds_train.samples = [all_samples[str(i)] for i in train_ids]
        ds_val = copy.copy(ds_val_all)
        ds_val.samples = [all_samples[str(i)] for i in val_ids]

        assert len(ds_train.samples) == 16, f"Filtered train samples must be 16, got {len(ds_train.samples)}"
        assert len(ds_train) == 128, f"Virtual train patches must be 128, got {len(ds_train)}"
        assert len(ds_val.samples) == 4, f"Filtered val samples must be 4, got {len(ds_val.samples)}"
        assert len(ds_val) == 4, f"Val length must be 4, got {len(ds_val)}"

        train_sampler = EpochSeededRandomSampler(ds_train, seed)
        workers = 2 if (os.name != "nt" and torch.cuda.is_available()) else 0
        train_loader = DataLoader(
            ds_train,
            batch_size=batch_size,
            sampler=train_sampler,
            num_workers=workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=seed_data_worker,
            generator=torch.Generator().manual_seed(seed + 9176),
        )
        val_loader = DataLoader(ds_val, batch_size=1, shuffle=False, num_workers=0)
        schedule_fingerprint = training_schedule_sha256(ds_train, train_sampler, epochs)

    # Verify update calculations
    updates_per_epoch = math.ceil(len(train_loader) / accum_steps)
    planned_updates = epochs * updates_per_epoch
    print(f"[SCHEDULE] Batches/epoch: {len(train_loader)} | Accum steps: {accum_steps} | Updates/epoch: {updates_per_epoch} | Planned: {planned_updates}")
    if not use_synthetic:
        assert updates_per_epoch == 8, f"Contract violation: Expected 8 updates/epoch, got {updates_per_epoch}"

    # Build model (or use paired pre-initialized model)
    if pre_initialized_model is not None:
        model = pre_initialized_model.to(device)
        print(f"[MODEL] Using pre-initialized paired model for {variant_name}")
    else:
        model = build_model({"model": variant_model_cfg}).to(device)
    profile_info = profile_model(model, device, full_size=(1, 3, full_size[0], full_size[1]), patch_size=(1, 3, crop_size, crop_size))
    print(f"[MODEL] Instantiated {variant_name}: {profile_info['total_params']:,} params | GFLOPs ({crop_size}x{crop_size}): {profile_info['gflops_288']} | Latency (608x608): {profile_info['latency_full_ms']:.2f} ms")

    # Optimizer & Scheduler
    lr = float(opt_cfg.get("learning_rate", 1e-3))
    weight_decay = float(opt_cfg.get("weight_decay", 0.05))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    warmup_epochs = int(sched_cfg.get("warmup_epochs", 10))
    warmup_updates = warmup_epochs * updates_per_epoch
    min_lr = float(sched_cfg.get("min_lr", 1e-6))
    scheduler = UpdateWarmupCosineScheduler(
        optimizer,
        warmup_updates=warmup_updates,
        total_updates=planned_updates,
        min_lr=min_lr,
    )

    # Loss function
    bce_w = float(loss_cfg.get("bce_weight", 0.5))
    dice_w = float(loss_cfg.get("dice_weight", 0.5))
    base_loss = DiceTverskyLoss(bce_weight=bce_w, dice_weight=dice_w, tversky_weight=0.0)
    use_deep_sup = bool(variant_model_cfg.get("deep_supervision", True))
    ds_weights = loss_cfg.get("deep_supervision_weights", [1.0, 0.4, 0.2])
    criterion = DeepSupervisionLoss(base_loss, weights=ds_weights) if use_deep_sup else base_loss

    # Mixed precision setup
    use_amp = (device.type == "cuda" and train_cfg.get("amp", True))
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0) if use_amp else None

    # Track updates
    completed_updates = 0
    def before_step():
        scheduler.set_update(completed_updates + 1)

    def after_step(success: bool):
        nonlocal completed_updates
        if success:
            completed_updates += 1

    # Directory and manifest setup
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    out_dir = output_base / variant_name / f"seed{seed}" / run_id
    out_dir.mkdir(parents=True, exist_ok=False)

    git_commit = "unknown"
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=WORKSPACE_ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        if res.returncode == 0:
            git_commit = res.stdout.strip()
    except Exception:
        pass

    manifest = {
        "protocol": "IJIES Leak-Free DRIVE 16/4 Evaluation",
        "variant": variant_name,
        "mode": mode,
        "seed": seed,
        "epochs": epochs,
        "run_id": run_id,
        "git_commit": git_commit,
        "device": str(device),
        "use_synthetic": use_synthetic,
        "paired_common_initialization": bool(pre_initialized_model is not None),
        "train_image_ids": train_ids,
        "val_image_ids": val_ids,
        "patches_per_image": ppi,
        "updates_per_epoch": updates_per_epoch,
        "planned_updates": planned_updates,
        "completed_updates": 0,
        "schedule_sha256": schedule_fingerprint,
        "profile": profile_info,
        "official_DRIVE_test_images_01_to_20_accessed": False,
        "crop_size": crop_size,
        "full_size": list(full_size),
        "use_mhca": bool(variant_model_cfg.get("use_mhca", True)),
        "batch_size": batch_size,
        "grad_accum_steps": accum_steps,
        "effective_batch_size": batch_size * accum_steps,
        "best_epoch": None,
        "best_val_f1_05": None,
        "optimal_tau_star": None,
        "val_f1_tau_star": None,
    }

    effective_cfg = copy.deepcopy(cfg)
    effective_cfg["model"] = copy.deepcopy(variant_model_cfg)
    if "training" not in effective_cfg:
        effective_cfg["training"] = {}
    effective_cfg["training"]["epochs"] = epochs
    effective_cfg["training"]["updates_per_epoch"] = updates_per_epoch
    effective_cfg["training"]["total_optimizer_updates"] = planned_updates
    effective_cfg["experiment"] = {
        "variant_name": variant_name,
        "mode": mode,
        "seed": seed,
        "paired_common_initialization": bool(pre_initialized_model is not None),
    }

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "config.yaml").write_text(yaml.safe_dump(effective_cfg, sort_keys=False), encoding="utf-8")

    # Training Loop
    history = []
    best_val_f1 = -1.0
    best_epoch = None
    best_weights_path = out_dir / "best_checkpoint.pth"

    eval_interval = 1 if mode in ("smoke", "diagnostic") else int(train_cfg.get("eval_interval", 1))

    for epoch in range(1, epochs + 1):
        ds_train.set_epoch(epoch)
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        epoch_loss, epoch_updates = train_one_epoch_checked(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            scaler=scaler,
            accum_steps=accum_steps,
            before_optimizer_step=before_step,
            after_optimizer_step=after_step,
            epoch=epoch,
        )

        if epoch_updates != updates_per_epoch:
            raise RuntimeError(f"Epoch {epoch}: Expected {updates_per_epoch} updates, got {epoch_updates}")

        # Validation evaluation across ALL 4 images at full canvas
        val_f1, val_iou = 0.0, 0.0
        if epoch % eval_interval == 0 or epoch == epochs:
            val_metrics_raw = evaluate_model(model, val_loader, device, threshold=0.50)
            val_f1 = float(val_metrics_raw["f1"])
            val_iou = float(val_metrics_raw["iou"])

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_epoch = epoch
                torch.save(model.state_dict(), best_weights_path)

                # Save complete training state for durable crash-resilient resumption
                training_state = {
                    "epoch": epoch,
                    "completed_updates": completed_updates,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scaler_state": scaler.state_dict() if scaler else None,
                    "rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                    "best_val_f1": best_val_f1,
                    "best_epoch": best_epoch,
                }
                torch.save(training_state, out_dir / "latest_training_state.pt")

                # Periodic Drive backup of best checkpoint for long training campaigns
                if gdrive_sync is not None and epochs > 5:
                    try:
                        sync_dest = Path(gdrive_sync) / "ijies_phase2" / variant_name / f"seed{seed}"
                        sync_to_google_drive(out_dir, sync_dest, verify_checksums=False)
                    except Exception as e:
                        print(f"[Warning] Periodic Drive backup failed: {e}")

        curr_lr = optimizer.param_groups[0]["lr"]
        history.append({
            "epoch": epoch,
            "train_loss": round(epoch_loss, 6),
            "val_f1": round(val_f1, 6),
            "val_iou": round(val_iou, 6),
            "completed_updates": completed_updates,
            "lr": f"{curr_lr:.6e}",
        })

        if epoch % max(1, epochs // 10) == 0 or epoch == epochs:
            print(f"Epoch {epoch:03d}/{epochs:03d} | Train Loss: {epoch_loss:.4f} | Val F1: {val_f1:.4f} | Val IoU: {val_iou:.4f} | Updates: {completed_updates}/{planned_updates}")

    # Write history CSV
    with open(out_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_f1", "val_iou", "completed_updates", "lr"])
        writer.writeheader()
        writer.writerows(history)

    # Save final weights
    torch.save(model.state_dict(), out_dir / "last_checkpoint.pth")
    if not best_weights_path.exists():
        torch.save(model.state_dict(), best_weights_path)

    # -------------------------------------------------------------------------
    # Threshold Sweep on RELOADED Best Checkpoint
    # -------------------------------------------------------------------------
    print(f"\n[EVALUATION] Reloading best checkpoint (Epoch {best_epoch}, Val F1={best_val_f1:.4f}) for tau* sweep...")
    model.load_state_dict(torch.load(best_weights_path, map_location=device))

    optimal_tau, agg_tau_star, agg_05, per_sample_val = sweep_threshold_on_validation(
        model=model,
        val_loader=val_loader,
        device=device,
        thresholds=np.arange(0.10, 0.91, 0.02),
    )
    print(f"[THRESHOLD LOCK] Optimal Tau* = {optimal_tau:.2f} | Val F1 @ Tau*: {agg_tau_star['f1']:.4f} (F1 @ 0.50: {agg_05['f1']:.4f})")

    # Save validation metrics JSON and per-sample CSV
    val_summary = {
        "variant": variant_name,
        "best_epoch": best_epoch,
        "optimal_tau": optimal_tau,
        "metrics_at_tau_star": agg_tau_star,
        "metrics_at_05": agg_05,
    }
    (out_dir / "val_metrics.json").write_text(json.dumps(val_summary, indent=2), encoding="utf-8")

    with open(out_dir / "per_sample_val_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_sample_val[0].keys()))
        writer.writeheader()
        writer.writerows(per_sample_val)

    # Update manifest with completed results
    manifest["completed_updates"] = completed_updates
    manifest["best_epoch"] = best_epoch
    manifest["best_val_f1_05"] = agg_05["f1"]
    manifest["optimal_tau_star"] = optimal_tau
    manifest["val_f1_tau_star"] = agg_tau_star["f1"]

    # -------------------------------------------------------------------------
    # Sealed Official Test Set Evaluation (Strictly opt-in)
    # -------------------------------------------------------------------------
    if evaluate_sealed_test:
        if mode in ("smoke", "diagnostic", "pilot"):
            raise ValueError(
                f"CRITICAL RESEARCH INTEGRITY VIOLATION: --evaluate-sealed-test is strictly forbidden in '{mode}' mode. "
                f"The Official DRIVE Test Set (images 01-20) can ONLY be evaluated in 'final_test' mode to prevent "
                f"exploratory data peeking and preserve benchmark integrity."
            )
        elif mode == "final_test":
            print(f"\n[SEALED TEST EVALUATION] Evaluating 20 Official Test Images with locked tau*={optimal_tau:.2f}...")
            resolved_root = resolve_data_dir(str(data_root) if data_root else None, dataset_name="DRIVE")
            ds_test = RetinalVesselDataset(
                data_root=str(resolved_root),
                dataset_name="DRIVE",
                split="test",
                input_size=full_size,
                crop_size=None,
                augment=False,
                seed=seed,
                patches_per_image=1,
                require_fov=True,
            )
            assert len(ds_test) == 20, f"Expected 20 official test images, got {len(ds_test)}"
            test_loader = DataLoader(ds_test, batch_size=1, shuffle=False)

            test_metrics_tau = evaluate_model(model, test_loader, device, threshold=optimal_tau, save_dir=out_dir / "test_preds_tau_star")
            test_metrics_05 = evaluate_model(model, test_loader, device, threshold=0.50, save_dir=out_dir / "test_preds_05")

            test_summary = {
                "variant": variant_name,
                "optimal_tau": optimal_tau,
                "metrics_at_tau_star": test_metrics_tau,
                "metrics_at_05": test_metrics_05,
            }
            (out_dir / "test_metrics.json").write_text(json.dumps(test_summary, indent=2), encoding="utf-8")
            manifest["official_DRIVE_test_images_01_to_20_accessed"] = True
            print(f"[SEALED TEST RESULTS] Test F1 @ Tau* ({optimal_tau:.2f}): {test_metrics_tau['f1']:.4f} | Test F1 @ 0.50: {test_metrics_05['f1']:.4f}")
    else:
        print("[SEALED TEST PRESERVED] Official test images 01–20 were NOT accessed. Test set remains strictly sealed.")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Durable sync to Google Drive if configured
    if gdrive_sync is not None:
        sync_dest = Path(gdrive_sync) / "ijies_phase2" / variant_name / f"seed{seed}"
        try:
            sync_to_google_drive(out_dir, sync_dest, verify_checksums=True)
            manifest["gdrive_synced"] = True
            (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        except Exception as e:
            print(f"[ERROR] Durable Google Drive sync failed: {e}")
            raise e

    res = {
        "variant": variant_name,
        "run_id": run_id,
        "best_epoch": best_epoch,
        "val_f1_05": agg_05["f1"],
        "optimal_tau": optimal_tau,
        "val_f1_tau_star": agg_tau_star["f1"],
        "completed_updates": completed_updates,
        "output_dir": str(out_dir),
    }

    del model, optimizer, train_loader, val_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return res


# -----------------------------------------------------------------------------
# CLI Entrypoint
# -----------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="IJIES Phase 2 E27-vNext & Ablation Campaign")
    parser.add_argument("--config", type=str, default="configs/ijies_e27_vnext_pilot.yml", help="Base config YAML")
    parser.add_argument("--ablation-config", type=str, default="configs/ijies_ablation_matrix.yml", help="Ablation matrix YAML")
    parser.add_argument("--variant", type=str, default="pilot_pair", help="Variant name, 'all', or 'pilot_pair' (M2 and M3)")
    parser.add_argument("--mode", type=str, default="smoke", choices=["smoke", "diagnostic", "pilot", "profile", "final_test"], help="Execution mode")
    parser.add_argument("--data-root", type=str, default=None, help="Root path to DRIVE dataset")
    parser.add_argument("--output-dir", type=str, default="outputs/ijies_phase2", help="Base output directory")
    parser.add_argument("--seed", type=int, default=3407, help="RNG seed")
    parser.add_argument("--epochs", type=int, default=None, help="Epoch count override")
    parser.add_argument("--crop-size", type=int, default=None, help="Crop size override (e.g. 288 or 384)")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size override (e.g. 4 or 2)")
    parser.add_argument("--accum-steps", type=int, default=None, help="Gradient accumulation steps override (e.g. 4 or 8)")
    parser.add_argument("--device", type=str, default=None, choices=["cuda", "cpu"], help="Device override")
    parser.add_argument("--synthetic-smoke", action="store_true", help="Use synthetic dataset for offline smoke testing")
    parser.add_argument("--evaluate-sealed-test", action="store_true", help="Explicitly evaluate sealed official test set (only allowed in final_test mode)")
    parser.add_argument("--gdrive-sync", type=str, default=None, help="Target path for Google Drive synchronization")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        cfg_path = WORKSPACE_ROOT / args.config
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ablation_cfg_path = Path(args.ablation_config)
    if not ablation_cfg_path.is_file():
        ablation_cfg_path = WORKSPACE_ROOT / args.ablation_config
    with open(ablation_cfg_path, "r", encoding="utf-8") as f:
        ablation_cfg = yaml.safe_load(f)

    # Apply CLI overrides if specified
    if args.crop_size is not None:
        if "data" not in cfg:
            cfg["data"] = {}
        cfg["data"]["crop_size"] = [int(args.crop_size), int(args.crop_size)]
        print(f"[OVERRIDE] CLI Crop Size set to {args.crop_size}x{args.crop_size}")
    if args.batch_size is not None:
        if "training" not in cfg:
            cfg["training"] = {}
        cfg["training"]["batch_size"] = int(args.batch_size)
        print(f"[OVERRIDE] CLI Batch Size set to {args.batch_size}")
    if args.accum_steps is not None:
        if "training" not in cfg:
            cfg["training"] = {}
        cfg["training"]["grad_accum_steps"] = int(args.accum_steps)
        print(f"[OVERRIDE] CLI Accum Steps set to {args.accum_steps}")

    # Set epochs based on mode or explicit override
    if args.epochs is not None:
        epochs = int(args.epochs)
    elif args.mode == "smoke":
        epochs = 1
    elif args.mode == "diagnostic":
        epochs = 5
    elif args.mode in ("pilot", "final_test"):
        epochs = int(cfg.get("training", {}).get("epochs", 100))
    else:  # profile
        epochs = 0

    device_str = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)
    print(f"[ENV] Operating Device: {device} | Mode: {args.mode} | Target Epochs: {epochs} | Seed: {args.seed}")

    base_model_cfg = cfg["model"]
    variants_dict = ablation_cfg["variants"]

    # Resolve variants to run
    variants_to_run = []
    if args.variant == "all":
        variants_to_run = list(variants_dict.keys())
    elif args.variant == "pilot_pair":
        # Controlled head-to-head isolating internal MHCA
        variants_to_run = ["M2_plus_fsf_grm_no_mhca", "M3_full_e27_vnext"]
    else:
        # Match variant name or shorthand (e.g. M0, M1, M2, M3, M4, M5)
        matched = None
        for k in variants_dict:
            if k == args.variant or k.startswith(f"{args.variant}_"):
                matched = k
                break
        if matched:
            variants_to_run = [matched]
        else:
            raise ValueError(f"Unknown variant '{args.variant}'. Available: {list(variants_dict.keys())} or 'pilot_pair', 'all'")

    if args.mode == "profile":
        print(f"\n{'='*70}\nPROFILING VARIANTS ON {device}\n{'='*70}")
        profile_results = []
        for v in variants_to_run:
            v_cfg = dict(base_model_cfg)
            v_cfg.update({k: val for k, val in variants_dict[v].items() if k != "description"})
            m = build_model({"model": v_cfg}).to(device)
            res = profile_model(m, device, full_size=(1, 3, 608, 608), patch_size=(1, 3, 288, 288))
            res["variant"] = v
            profile_results.append(res)
            print(f"{v:30s} | Params: {res['total_params']:,} | GFLOPs(288): {res['gflops_288']} | Latency: {res['latency_full_ms']:.2f} ms | VRAM: {res['peak_vram_mb']:.1f} MB")
        
        prof_out = Path(args.output_dir) / "profiling_summary.json"
        prof_out.parent.mkdir(parents=True, exist_ok=True)
        prof_out.write_text(json.dumps(profile_results, indent=2), encoding="utf-8")
        print(f"\nProfiling report saved to {prof_out}")
        return

    # Paired initialization for pilot pair to eliminate weight init variance
    paired_models_map = {}
    if args.variant == "pilot_pair":
        print(f"\n{'='*70}\n[PAIRED INITIALIZATION] Building paired M2 and M3 with identical shared state dict\n{'='*70}")
        seed_all(args.seed)
        m2_cfg = dict(base_model_cfg)
        m2_cfg.update({k: val for k, val in variants_dict["M2_plus_fsf_grm_no_mhca"].items() if k != "description"})
        m2_model = build_model({"model": m2_cfg})

        seed_all(args.seed)
        m3_cfg = dict(base_model_cfg)
        m3_cfg.update({k: val for k, val in variants_dict["M3_full_e27_vnext"].items() if k != "description"})
        m3_model = build_model({"model": m3_cfg})

        common_cnt, ident_cnt, diff_cnt = init_paired_models(m2_model, m3_model)
        assert diff_cnt == 0, f"Paired initialization failed: {diff_cnt} common parameters differ!"
        assert ident_cnt == common_cnt, f"Paired initialization mismatch: {ident_cnt} != {common_cnt}"
        print(f"[PAIRED INITIALIZATION] Successfully synchronized {ident_cnt}/{common_cnt} common state tensors (0 differ).")
        paired_models_map["M2_plus_fsf_grm_no_mhca"] = m2_model
        paired_models_map["M3_full_e27_vnext"] = m3_model

    # Execute training runs
    results = []
    for v in variants_to_run:
        v_model_cfg = dict(base_model_cfg)
        v_model_cfg.update({k: val for k, val in variants_dict[v].items() if k != "description"})
        pre_init = paired_models_map.pop(v, None)
        res = run_variant_experiment(
            variant_name=v,
            variant_model_cfg=v_model_cfg,
            cfg=cfg,
            mode=args.mode,
            seed=args.seed,
            epochs=epochs,
            device=device,
            data_root=args.data_root,
            output_base=Path(args.output_dir),
            use_synthetic=args.synthetic_smoke,
            evaluate_sealed_test=args.evaluate_sealed_test,
            gdrive_sync=Path(args.gdrive_sync) if args.gdrive_sync else None,
            pre_initialized_model=pre_init,
        )
        del pre_init
        if device.type == "cuda":
            torch.cuda.empty_cache()
        results.append(res)

    print(f"\n{'='*70}\nCAMPAIGN SUMMARY ({args.mode.upper()})\n{'='*70}")
    for r in results:
        print(f"Variant: {r['variant']:30s} | Val F1@0.50: {r['val_f1_05']:.4f} | Val F1@Tau* ({r['optimal_tau']:.2f}): {r['val_f1_tau_star']:.4f} | Updates: {r['completed_updates']}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
