"""Exact upstream architecture wrapper. No edits to FSGNet_OFFICIAL_UNMODIFIED.py.

Official heads return probabilities. Training code expects logits; this adapter
converts *only the output representation*. It does NOT make the optimizer,
preprocessing, loss or inference identical to upstream's published protocol.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import torch
from torch import nn

UPSTREAM_SOURCE = Path(__file__).resolve().parents[1] / "vendor" / "FSGNet_OFFICIAL_UNMODIFIED.py"
HAS_UPSTREAM_VENDOR = UPSTREAM_SOURCE.is_file()
UPSTREAM_SHA256 = hashlib.sha256(UPSTREAM_SOURCE.read_bytes()).hexdigest() if HAS_UPSTREAM_VENDOR else None


def _import_upstream_fsgnet():
    if not UPSTREAM_SOURCE.is_file():
        raise FileNotFoundError(
            "Third-party file src/vendor/FSGNet_OFFICIAL_UNMODIFIED.py is excluded from this public "
            "release (see THIRD_PARTY_NOTICES.md). Run "
            "`python scripts/setup_upstream_fsgnet.py --accept-upstream-notice` to fetch it from "
            "the pinned upstream revision locally."
        )
    from src.vendor.FSGNet_OFFICIAL_UNMODIFIED import FSGNet

    return FSGNet


class UpstreamFSGLogitAdapter(nn.Module):
    def __init__(self, base_c=64, depths=(3, 3, 9, 3), kernel_size=3, eps=1e-6):
        super().__init__()
        FSGNet = _import_upstream_fsgnet()
        self.backbone = FSGNet(
            channel=3,
            n_classes=1,
            base_c=base_c,
            depths=depths,
            kernel_size=kernel_size,
        )
        self.eps = float(eps)

    def forward(self, x):
        outputs = self.backbone(x)
        return tuple(torch.logit(o.clamp(self.eps, 1 - self.eps)) for o in outputs)
