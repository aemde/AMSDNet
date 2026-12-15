"""Fail-fast training for FSG-Net numerical diagnosis; no silent nonfinite loss.

Mode v4.3: same optimizer, loss terms, accumulation, warmup/cosine, data split
as v4 pilot. The model forward can run under AMP, but the logits loss is
computed in float32 OUTSIDE autocast. AMP gradient skips are treated as
explicit failures in diagnostic/confirmation runs.
"""
from __future__ import annotations
import contextlib
import math
import torch


def _bad_tensor(t):
    return isinstance(t, torch.Tensor) and not bool(torch.isfinite(t).all().item())


def train_one_epoch_checked(model, loader, optimizer, criterion, device, scaler=None,
                            accum_steps=1, before_optimizer_step=None,
                            after_optimizer_step=None, epoch=None):
    model.train()
    accum_steps = max(1, int(accum_steps))
    optimizer.zero_grad(set_to_none=True)
    losses = []
    updates = 0
    batches = 0
    for step, batch in enumerate(loader):
        images = batch['image'].to(device, non_blocking=True)
        targets = batch['label'].to(device, non_blocking=True)
        autocast = torch.amp.autocast('cuda') if scaler is not None else contextlib.nullcontext()
        with autocast:
            outputs = model(images)
        if isinstance(outputs, torch.Tensor):
            outputs = (outputs,)
        if not isinstance(outputs, (list, tuple)) or not outputs:
            raise RuntimeError('Unexpected model outputs')
        for head_i, tensor in enumerate(outputs):
            if _bad_tensor(tensor):
                raise FloatingPointError(f'Nonfinite raw FSG logits at epoch={epoch}, microbatch={step}, head={head_i}')
        # Explicit FP32 for BCEWithLogits / Dice / Tversky reductions.
        # No autocast context around loss.
        outputs_fp32 = tuple(t.float() for t in outputs)
        loss = criterion(outputs_fp32 if len(outputs_fp32) != 1 else outputs_fp32[0], targets.float())
        if not bool(torch.isfinite(loss).all().item()):
            raise FloatingPointError(f'Nonfinite FSG loss at epoch={epoch}, microbatch={step}; stop to preserve audit')
        group_start = (step // accum_steps)*accum_steps
        denom = min(accum_steps, len(loader) - group_start)
        if scaler is None:
            (loss / denom).backward()
        else:
            scaler.scale(loss / denom).backward()
        batches += 1
        losses.append(float(loss.detach().item()))
        boundary = (step + 1) % accum_steps == 0 or (step + 1) == len(loader)
        if not boundary:
            continue
        if scaler is not None:
            scaler.unscale_(optimizer)
        # Check *all* grads, not just a proxy norm.
        named_grads = [(name, p.grad) for name, p in model.named_parameters() if p.grad is not None]
        if named_grads and not bool(torch.stack([torch.isfinite(g).all() for _, g in named_grads]).all().item()):
            for name, g in named_grads:
                if _bad_tensor(g):
                    raise FloatingPointError(f'Nonfinite gradient at epoch={epoch}, microbatch={step}, param={name}')
            raise FloatingPointError(f'Nonfinite gradient at epoch={epoch}, microbatch={step}')
        if before_optimizer_step:
            before_optimizer_step()
        if scaler is None:
            optimizer.step()
            success = True
        else:
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            success = scaler.get_scale() >= previous_scale
            if not success:
                raise FloatingPointError(f'AMP optimizer update skipped at epoch={epoch}, microbatch={step}; scale={previous_scale}')
        if after_optimizer_step:
            after_optimizer_step(success)
        updates += 1
        optimizer.zero_grad(set_to_none=True)
    if batches == 0:
        raise RuntimeError('Empty training loader')
    return float(sum(losses) / len(losses)), updates
