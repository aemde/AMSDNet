from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft Dice Loss for binary segmentation."""
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1).float()
        intersection = (probs_flat * targets_flat).sum()
        dice = (2.0 * intersection + self.eps) / (probs_flat.sum() + targets_flat.sum() + self.eps)
        return 1.0 - dice


class SoftTverskyLoss(nn.Module):
    """Soft Tversky loss with asymmetric alpha/beta penalizing False Negatives on thin vessels."""
    def __init__(self, alpha: float = 0.35, beta: float = 0.65, eps: float = 1e-6):
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.eps = float(eps)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1).float()

        tp = (probs_flat * targets_flat).sum()
        fp = (probs_flat * (1.0 - targets_flat)).sum()
        fn = ((1.0 - probs_flat) * targets_flat).sum()

        tversky = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        return 1.0 - tversky


class DiceTverskyLoss(nn.Module):
    """BCEWithLogits + Soft Dice + Soft Tversky Loss combination matching E27."""
    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        tversky_weight: float = 1.0,
        alpha: float = 0.35,
        beta: float = 0.65,
        tversky_alpha: float | None = None,
        tversky_beta: float | None = None,
        eps: float = 1e-6,
        **kwargs,
    ):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss(eps=eps)
        a = tversky_alpha if tversky_alpha is not None else alpha
        b = tversky_beta if tversky_beta is not None else beta
        self.tversky = SoftTverskyLoss(alpha=a, beta=b, eps=eps)
        self.w_bce = float(bce_weight)
        self.w_dice = float(dice_weight)
        self.w_tversky = float(tversky_weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets_f = targets.float()
        loss_bce = self.bce(logits, targets_f)
        loss_dice = self.dice(logits, targets_f) if self.w_dice > 0 else 0.0
        loss_tversky = self.tversky(logits, targets_f) if self.w_tversky > 0 else 0.0
        return self.w_bce * loss_bce + self.w_dice * loss_dice + self.w_tversky * loss_tversky


class DeepSupervisionLoss(nn.Module):
    """Multi-Scale Deep Supervision Loss: out1 (1.0) + out2 (0.5) + out3 (0.25)."""
    def __init__(self, base_criterion: nn.Module, weights: list[float] = [1.0, 0.5, 0.25]):
        super().__init__()
        self.criterion = base_criterion
        self.weights = weights

    def forward(self, outputs, target: torch.Tensor) -> torch.Tensor:
        if isinstance(outputs, torch.Tensor):
            return self.criterion(outputs, target)
        
        out1, out2, out3 = outputs
        l1 = self.criterion(out1, target)
        l2 = self.criterion(out2, F.interpolate(target, size=out2.shape[-2:], mode="nearest"))
        l3 = self.criterion(out3, F.interpolate(target, size=out3.shape[-2:], mode="nearest"))
        return self.weights[0] * l1 + self.weights[1] * l2 + self.weights[2] * l3
