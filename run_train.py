import argparse
import json
import re
import subprocess
import uuid
from datetime import datetime, timezone
import random
import math
from pathlib import Path
import yaml
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.models import build_model
from src.data import RetinalVesselDataset, resolve_data_dir
from src.data.reproducibility import EpochSeededRandomSampler, seed_data_worker, training_schedule_sha256
from src.losses import DiceTverskyLoss, DeepSupervisionLoss
from src.engine import train_one_epoch, evaluate_model, WarmupCosineScheduler, UpdateWarmupCosineScheduler, sync_to_google_drive


def set_seed(seed: int = 3407):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def main():
    parser = argparse.ArgumentParser(description="Train AMSD-Net")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    parser.add_argument("--data-root", type=str, default=None, help="Path to dataset root")
    parser.add_argument("--gdrive-sync", type=str, default=None, help="Path to Google Drive checkpoint directory")
    parser.add_argument("--skip-test", action="store_true", help="Skip final test evaluation after training")
    parser.add_argument("--evaluate-test", action="store_true", help="Explicitly evaluate official test after an experimental run")
    parser.add_argument("--output-root", default="outputs/experiments", help="Output base for experimental runs (legacy run paths unchanged)")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = args.seed if args.seed is not None else cfg.get("train", {}).get("seed", 3407)
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Training on device: {device} | Seed: {seed}")

    # Build Model
    model = build_model(cfg).to(device)

    # Data Loaders
    d_cfg = cfg.get("dataset", {})
    raw_data_root = args.data_root if args.data_root else d_cfg.get("data_root", "auto")
    d_name = d_cfg.get("name", "DRIVE")
    data_root = resolve_data_dir(raw_data_root, d_name)
    input_size = tuple(d_cfg.get("input_size", [608, 608]))
    crop_size = d_cfg.get("crop_size", 288)
    batch_size = d_cfg.get("batch_size", 4)
    num_workers = int(d_cfg.get("num_workers", 2 if torch.cuda.is_available() else 0))

    print(f"[*] Resolved dataset directory: {data_root} | Dataset: {d_name}")

    # Existing paper/legacy configs remain unchanged. Experimental configs use
    # fixed validation cohort and independent crops per image on every epoch.
    experimental = "attention_mode" in cfg.get("model", {})
    split_seed = int(d_cfg.get("val_split_seed", 3407 if experimental else seed))
    patches_per_image = int(d_cfg.get("patches_per_image", 1)) if experimental else 1
    reproducible = experimental and d_cfg.get("data_rng_mode", "legacy_v2") == "indexed_v3"
    data_seed = int(seed)
    if patches_per_image < 1:
        raise ValueError("dataset.patches_per_image must be >= 1")
    train_ds = RetinalVesselDataset(
        data_root=str(data_root), split="train", dataset_name=d_name, input_size=input_size, crop_size=crop_size, augment=True, seed=split_seed,
        patches_per_image=patches_per_image, require_fov=experimental,
        deterministic_sampling=reproducible, data_seed=data_seed
    )
    val_ds = RetinalVesselDataset(
        data_root=str(data_root), split="val", dataset_name=d_name, input_size=input_size, crop_size=None, augment=False, seed=split_seed, require_fov=experimental
    )

    if len(train_ds) == 0:
        print(f"\n[!] ERROR: Dataset {d_name} tidak ditemukan atau kosong di: {data_root}")
        print("[*] Petunjuk lokasi dataset:")
        print("    1. Pastikan Google Drive sudah di-mount: from google.colab import drive; drive.mount('/content/drive')")
        print("    2. Periksa path folder dataset DRIVE Anda di Drive (misal: /content/drive/MyDrive/Dataset/DRIVE atau /content/dataset/DRIVE)")
        print("    3. Anda dapat menentukan path langsung via CLI:")
        print("       python run_train.py --config configs/drive_amsdnet.yml --data-root /content/drive/MyDrive/Dataset/DRIVE")
        return

    print(f"[*] Dataset cohorts: Train = {len(train_ds.samples)} images x {train_ds.patches_per_image} crops/epoch "
          f"= {len(train_ds)} training patches | Validation = {len(val_ds)} full images | split seed = {split_seed}")

    if reproducible:
        # Explicit seed-locked sampling; no dependence on architecture RNG.
        train_sampler = EpochSeededRandomSampler(train_ds, seed=data_seed)
        worker_generator = torch.Generator().manual_seed(data_seed + 9176)
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=train_sampler,
            num_workers=num_workers, pin_memory=torch.cuda.is_available(),
            worker_init_fn=seed_data_worker, generator=worker_generator,
            persistent_workers=False,
        )
        val_loader = DataLoader(
            val_ds, batch_size=1, shuffle=False,
            num_workers=max(0, num_workers // 2),
            generator=torch.Generator().manual_seed(data_seed + 17171),
        )
        print(f"[*] Paired data RNG indexed_v3 enabled: data seed={data_seed}; worker-independent crop/augmentation")
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=torch.cuda.is_available())
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=max(0, num_workers // 2))

    # Losses & Optimizer
    l_cfg = cfg.get("loss", {})
    base_loss = DiceTverskyLoss(
        bce_weight=l_cfg.get("bce_weight", 0.5),
        dice_weight=l_cfg.get("dice_weight", 0.5),
        tversky_weight=l_cfg.get("tversky_weight", 1.0),
        alpha=l_cfg.get("tversky_alpha", 0.35),
        beta=l_cfg.get("tversky_beta", 0.65),
    )
    criterion = DeepSupervisionLoss(base_loss, weights=[1.0, 0.5, 0.25])

    t_cfg = cfg.get("train", {})
    lr = float(t_cfg.get("lr", 1e-3))
    epochs = int(t_cfg.get("epochs", 300))
    warmup = int(t_cfg.get("warmup_epochs", 20))
    weight_decay = float(t_cfg.get("weight_decay", 0.05))
    accum_steps = int(t_cfg.get("grad_accum", 4))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if experimental:
        updates_per_epoch = math.ceil(len(train_loader) / max(1, accum_steps))
        scheduler = UpdateWarmupCosineScheduler(
            optimizer,
            warmup_updates=warmup * updates_per_epoch,
            total_updates=epochs * updates_per_epoch,
        )
        completed_optimizer_steps = 0
        def before_optimizer_step():
            scheduler.set_update(completed_optimizer_steps + 1)
        def after_optimizer_step(success):
            nonlocal completed_optimizer_steps
            if success:
                completed_optimizer_steps += 1
        print(f"[*] Optimizer updates: {updates_per_epoch}/epoch, "
              f"{epochs*updates_per_epoch} planned; warmup updates: {warmup*updates_per_epoch}")
    else:
        scheduler = WarmupCosineScheduler(optimizer, warmup_epochs=warmup, max_epochs=epochs)
    if torch.cuda.is_available() and t_cfg.get("amp", True):
        try:
            scaler = torch.amp.GradScaler("cuda")
        except (AttributeError, TypeError):
            scaler = torch.cuda.amp.GradScaler()
    else:
        scaler = None

    # Training Loop
    # Experimental branch saves first evaluated epoch even for F1=0.
    best_f1 = float("-inf") if experimental else 0.0
    m_name = cfg.get("model", {}).get("name", "AMSDNet")
    ckpt_dir = Path("outputs/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if experimental:
        # New attention experiments NEVER share legacy or other-variant filenames.
        exp_name = str(cfg.get("experiment", {}).get("name", "attention_trial"))
        exp_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", exp_name)[:100]
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
        run_dir = Path(args.output_root) / d_name / exp_name / f"seed{seed}" / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        ckpt_path = run_dir / "best_f1.pt"
        ckpt_model_path = ckpt_path
        history_path = run_dir / "history.csv"
        sync_dir = (Path(args.gdrive_sync) / d_name / exp_name / f"seed{seed}" / run_id) if args.gdrive_sync else None
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
        manifest = {
            "experiment": exp_name, "dataset": d_name, "seed": int(seed),
            "run_id": run_id, "git_commit": commit.stdout.strip() if commit.returncode == 0 else "unknown",
            "model_mode": cfg["model"]["attention_mode"],
            "train_ids": [item["id"] for item in train_ds.samples],
            "val_ids": [item["id"] for item in val_ds.samples],
            "validation_threshold": 0.5,
            "test_evaluation_requested": bool(args.evaluate_test),
            "effective_batch_nominal": batch_size * accum_steps,
            "train_cohort_size": len(train_ds.samples),
            "train_patch_count_per_epoch": len(train_ds),
            "patches_per_image": train_ds.patches_per_image,
            "val_split_seed": split_seed,
            "planned_updates_per_epoch": updates_per_epoch,
            "planned_total_updates": epochs * updates_per_epoch,
            "warmup_updates": warmup * updates_per_epoch,
            "optimizer_schedule_unit": "successful_optimizer_updates",
            "data_rng_mode": "indexed_v3" if reproducible else "legacy_v2",
            **({
                "data_seed": data_seed,
                "data_sampler": "EpochSeededRandomSampler",
                "data_schedule_sha256": training_schedule_sha256(train_ds, train_sampler, epochs),
                "data_epoch_seeded": True,
                "persistent_workers": False,
                "data_rng_formula": "blake2b(amsd-indexed-v3|data_seed|epoch|virtual_index|image_id)",
            } if reproducible else {}),
        }
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        if sync_dir:
            sync_to_google_drive(run_dir / "manifest.json", sync_dir)
            sync_to_google_drive(run_dir / "config.yaml", sync_dir)
        print(f"[*] EXPERIMENTAL RUN (isolated): {run_dir}")
        print("[*] Official test disabled by default for experimental variants.")
    else:
        # Legacy behavior unchanged so historical notebooks remain compatible.
        ckpt_path = ckpt_dir / f"{d_name}_seed{seed}_best_f1.pt"
        ckpt_model_path = ckpt_dir / f"{d_name}_{m_name}_seed{seed}_best_f1.pt"
        history_path = ckpt_dir / f"{d_name}_{m_name}_seed{seed}_history.csv"
        sync_dir = Path(args.gdrive_sync) if args.gdrive_sync else None
        print("[!] Legacy output filenames can overwrite previous legacy checkpoints.")
    history = []

    print(f"[*] Starting training for {epochs} epochs (grad_accum={accum_steps}, lr={lr})...")
    for epoch in range(1, epochs + 1):
        if reproducible:
            # Must be set BEFORE iterator creation for multiprocessing workers.
            train_ds.set_epoch(epoch)
            train_sampler.set_epoch(epoch)
        loss = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler,
                               accum_steps=accum_steps,
                               normalize_incomplete_accumulation=experimental,
                               before_optimizer_step=(before_optimizer_step if experimental else None),
                               after_optimizer_step=(after_optimizer_step if experimental else None))
        if not experimental:
            scheduler.step(epoch)  # preserve historical behavior

        if epoch % t_cfg.get("eval_interval", 5) == 0 or epoch == epochs:
            metrics = evaluate_model(model, val_loader, device, threshold=0.5)
            f1 = metrics["f1"]
            print(f"[Epoch {epoch:03d}/{epochs:03d}] Loss: {loss:.4f} | Val F1: {f1:.4f} | IoU: {metrics['iou']:.4f} | clDice: {metrics['cldice']:.4f}")

            # Record training progression
            rec = {
                "epoch": epoch,
                "loss": float(loss),
                "lr": float(optimizer.param_groups[0]["lr"]),
                **({"optimizer_updates": completed_optimizer_steps} if experimental else {}),
                **{f"val_{k}": float(v) for k, v in metrics.items()}
            }
            history.append(rec)
            try:
                import pandas as pd
                pd.DataFrame(history).to_csv(history_path, index=False, float_format="%.6f")
                if sync_dir:
                    sync_to_google_drive(history_path, sync_dir)
            except Exception:
                pass

            if f1 > best_f1:
                best_f1 = f1
                payload = {"epoch": epoch, "state_dict": model.state_dict(), "metrics": metrics, "config": cfg}
                torch.save(payload, ckpt_path)
                if ckpt_model_path != ckpt_path:
                    torch.save(payload, ckpt_model_path)
                print(f"  --> Saved new best checkpoint to {ckpt_model_path} (Val F1: {best_f1:.4f})")

                if sync_dir:
                    sync_to_google_drive(ckpt_path, sync_dir)
                    if ckpt_model_path != ckpt_path:
                        sync_to_google_drive(ckpt_model_path, sync_dir)

    print(f"\n[*] Training completed! Best Validation F1: {best_f1:.4f}")

    # Official Test Split Evaluation
    if not args.skip_test and (not experimental or args.evaluate_test):
        test_ds = RetinalVesselDataset(
            data_root=str(data_root), split="test", dataset_name=d_name, input_size=input_size, crop_size=None, augment=False,
            require_fov=experimental
        )
        if len(test_ds) > 0:
            print(f"\n[*] Evaluating best checkpoint on Official Test Split ({len(test_ds)} test images)...")
            best_ckpt = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(best_ckpt["state_dict"])
            test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)
            test_metrics = evaluate_model(model, test_loader, device, threshold=0.5,
                                          save_dir=run_dir / "test" if experimental else None)
            if experimental:
                (run_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
                if sync_dir:
                    sync_to_google_drive(run_dir / "test_metrics.json", sync_dir)
                    sync_to_google_drive(run_dir / "test" / "per_sample_metrics.csv", sync_dir)

            print("=== OFFICIAL TEST EVALUATION REPORT (Threshold 0.5) ===")
            for k, v in test_metrics.items():
                print(f"  {k:15s}: {v:.6f}")
        else:
            print("[*] Official test split not available or empty; skipping test evaluation.")
    elif experimental:
        print("[*] Experimental run complete. Official test intentionally NOT evaluated.")


if __name__ == "__main__":
    main()
