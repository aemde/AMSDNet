import os
import math
from pathlib import Path
import torch
import numpy as np
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable
from ..metrics.evaluator import evaluate_metrics

class WarmupCosineScheduler:
    """Warmup + Cosine Annealing Learning Rate Scheduler."""
    def __init__(self, optimizer, warmup_epochs: int, max_epochs: int, min_lr: float = 1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.min_lr = min_lr
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]

    def step(self, epoch: int):
        if epoch < self.warmup_epochs:
            factor = float(epoch + 1) / float(max(1, self.warmup_epochs))
            for group, base in zip(self.optimizer.param_groups, self.base_lrs):
                group["lr"] = base * factor
        else:
            progress = float(epoch - self.warmup_epochs) / float(max(1, self.max_epochs - self.warmup_epochs))
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            for group, base in zip(self.optimizer.param_groups, self.base_lrs):
                group["lr"] = self.min_lr + (base - self.min_lr) * cosine_decay



class UpdateWarmupCosineScheduler:
    """Update-based warmup/cosine for new experiments, not legacy checkpoints.

    ``set_update(k)`` sets the LR just BEFORE the kth optimizer update (1-based).
    An update with a skipped AMP optimizer step must not consume schedule time.
    """
    def __init__(self, optimizer, warmup_updates: int, total_updates: int, min_lr: float = 1e-6):
        self.optimizer = optimizer
        self.warmup_updates = int(warmup_updates)
        self.total_updates = int(total_updates)
        self.min_lr = float(min_lr)
        if self.total_updates < 1 or self.warmup_updates < 0:
            raise ValueError("total_updates must be >= 1 and warmup_updates >= 0")
        self.warmup_updates = min(self.warmup_updates, self.total_updates)
        self.base_lrs = [float(g["lr"]) for g in optimizer.param_groups]

    def set_update(self, update: int):
        k = min(max(int(update), 1), self.total_updates)
        for g, base in zip(self.optimizer.param_groups, self.base_lrs):
            if self.warmup_updates and k <= self.warmup_updates:
                lr = base * k / self.warmup_updates
            else:
                progress = (k - self.warmup_updates - 1) / max(1, self.total_updates - self.warmup_updates - 1)
                progress = min(max(progress, 0.0), 1.0)
                lr = self.min_lr + (base - self.min_lr) * (1 + math.cos(math.pi * progress)) / 2
            g["lr"] = lr

def train_one_epoch(model, loader, optimizer, criterion, device, scaler=None, accum_steps: int = 1, normalize_incomplete_accumulation: bool = False, before_optimizer_step=None, after_optimizer_step=None):
    model.train()
    total_loss = 0.0
    accum_steps = max(1, int(accum_steps))
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(tqdm(loader, desc="Training", leave=False)):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        # In experimental mode, correctly normalize the final partial
        # accumulation group (legacy behavior preserved by default).
        denom = accum_steps
        if normalize_incomplete_accumulation:
            group_start = (step // accum_steps) * accum_steps
            denom = min(accum_steps, len(loader) - group_start)

        if scaler:
            autocast_ctx = torch.amp.autocast("cuda") if hasattr(torch, "amp") and hasattr(torch.amp, "autocast") else torch.cuda.amp.autocast()
            with autocast_ctx:
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss_scaled = loss / denom
            scaler.scale(loss_scaled).backward()
            if (step + 1) % accum_steps == 0 or (step + 1) == len(loader):
                if before_optimizer_step is not None:
                    before_optimizer_step()
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                success = scaler.get_scale() >= previous_scale
                if after_optimizer_step is not None:
                    after_optimizer_step(success)
                optimizer.zero_grad(set_to_none=True)
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss_scaled = loss / denom
            loss_scaled.backward()
            if (step + 1) % accum_steps == 0 or (step + 1) == len(loader):
                if before_optimizer_step is not None:
                    before_optimizer_step()
                optimizer.step()
                if after_optimizer_step is not None:
                    after_optimizer_step(True)
                optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item()
    return total_loss / max(1, len(loader))

@torch.no_grad()
def evaluate_model(model, loader, device, threshold: float = 0.5, save_dir: str | Path | None = None):
    model.eval()
    all_metrics = []
    save_path = Path(save_dir) if save_dir else None
    if save_path:
        save_path.mkdir(parents=True, exist_ok=True)

    for batch in tqdm(loader, desc="Evaluating", leave=False):
        images = batch["image"].to(device)
        labels = batch["label"].cpu().numpy()
        fovs = batch["fov"].cpu().numpy()
        ids = batch.get("id", ["sample"])

        # Inference uses full resolution main head (out1)
        logits = model(images)
        if isinstance(logits, tuple):
            logits = logits[0]
        probs = torch.sigmoid(logits).cpu().numpy()

        for b in range(len(images)):
            m = evaluate_metrics(labels[b, 0], probs[b, 0], threshold=threshold, fov=fovs[b, 0])
            sid = ids[b] if isinstance(ids, list) and b < len(ids) else f"sample_{b}"
            m["sample_id"] = sid
            all_metrics.append(m)

            if save_path:
                from PIL import Image
                pred_bin = ((probs[b, 0] >= float(threshold)) * 255).astype(np.uint8)
                Image.fromarray(pred_bin).save(save_path / f"{sid}_pred.png")
                prob_gray = (np.clip(probs[b, 0], 0, 1) * 255).astype(np.uint8)
                Image.fromarray(prob_gray).save(save_path / f"{sid}_prob.png")
                gt_bin = ((labels[b, 0] > 0.5) * 255).astype(np.uint8)
                if not (save_path / f"{sid}_gt.png").exists():
                    Image.fromarray(gt_bin).save(save_path / f"{sid}_gt.png")

    if save_path and all_metrics:
        import pandas as pd
        df_samples = pd.DataFrame(all_metrics)
        col_order = ["sample_id"] + [c for c in df_samples.columns if c != "sample_id"]
        df_samples[col_order].to_csv(save_path / "per_sample_metrics.csv", index=False, float_format="%.6f")

    # Aggregate means
    agg = {}
    metric_keys = [k for k in all_metrics[0].keys() if k != "sample_id"]
    for k in metric_keys:
        agg[k] = float(np.mean([m[k] for m in all_metrics]))
    return agg
