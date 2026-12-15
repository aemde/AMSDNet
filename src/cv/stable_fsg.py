"""FSG-Net upstream architecture with numerically stable raw-logit outputs.

The upstream vendor file is NEVER edited. The three output-layer Sigmoids
have no parameters; substituting nn.Identity at model instantiation exposes
pre-sigmoid logits, with the *same parameter state-dict layout* as upstream.
This is an interface adaptation for a logits-based common loss and evaluation,
not a claim that the upstream publication's full training recipe was reproduced.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import torch
from torch import nn

UPSTREAM_SOURCE = Path(__file__).resolve().parents[1] / "vendor" / "FSGNet_OFFICIAL_UNMODIFIED.py"
HAS_UPSTREAM_VENDOR = UPSTREAM_SOURCE.is_file()
EXPECTED_UPSTREAM_NORMALIZED_SHA256 = "fc8127b1b24d4dd8f2973f8ad3e9365b8278c287db69983df9b644a856757632"
UPSTREAM_SHA256 = hashlib.sha256(UPSTREAM_SOURCE.read_bytes()).hexdigest() if HAS_UPSTREAM_VENDOR else None
UPSTREAM_NORMALIZED_SHA256 = (
    hashlib.sha256(UPSTREAM_SOURCE.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if HAS_UPSTREAM_VENDOR
    else None
)
HEADS = ("output_layer1", "output_layer2", "output_layer3")


def _load_verified_upstream_fsgnet():
    if not UPSTREAM_SOURCE.is_file():
        raise FileNotFoundError(
            "Third-party file src/vendor/FSGNet_OFFICIAL_UNMODIFIED.py is excluded from this public "
            "release (see THIRD_PARTY_NOTICES.md). Run "
            "`python scripts/setup_upstream_fsgnet.py --accept-upstream-notice` to download the "
            "verified upstream revision locally."
        )
    norm_sha = hashlib.sha256(UPSTREAM_SOURCE.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if norm_sha != EXPECTED_UPSTREAM_NORMALIZED_SHA256:
        raise RuntimeError("FSG upstream source differs beyond line-ending normalization; abort before training")
    from src.vendor.FSGNet_OFFICIAL_UNMODIFIED import FSGNet

    return FSGNet


def expose_upstream_logits(backbone: nn.Module) -> nn.Module:
    """Replace ONLY the parameter-free final Sigmoid of each output head."""
    for name in HEADS:
        head = getattr(backbone, name)
        if not isinstance(head, nn.Sequential) or not isinstance(head[-1], nn.Sigmoid):
            raise TypeError(f"Unexpected upstream output head: {name}; refuse adaptation")
        head[-1] = nn.Identity()
    return backbone


class UpstreamFSGStableLogits(nn.Module):
    def __init__(self, base_c=64, depths=(3, 3, 9, 3), kernel_size=3):
        super().__init__()
        FSGNet = _load_verified_upstream_fsgnet()
        self.backbone = expose_upstream_logits(
            FSGNet(
                channel=3,
                n_classes=1,
                base_c=int(base_c),
                depths=tuple(depths),
                kernel_size=int(kernel_size),
            )
        )

    def forward(self, x):
        outputs = self.backbone(x)
        if not isinstance(outputs, tuple) or len(outputs) != 3:
            raise RuntimeError("FSG-Net expected (out_1,out_2,out_3)")
        # Loss runs in FP32 outside AMP; explicit FP32 casting preserves graph.
        return tuple(t.float() for t in outputs)
