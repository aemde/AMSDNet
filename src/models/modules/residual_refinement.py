import torch
import torch.nn as nn
import torch.nn.functional as F
from .convnext_block import ConvBNAct
from .cross_attention import EfficientCrossAttention2D


class ResidualGuidedRefinementLite(nn.Module):
    """Guided Residual Module Lite (GRM-Lite) with Multi-Head Cross-Attention (MHCA).
    
    Architecture (E27 Specification):
    1. Alignment & Projection: guide context projected to match feature dimension.
    2. Multi-Head Cross-Attention (MHCA):
       - Query (Q): Decoder feature (receptive field for boundary location).
       - Key & Value (K, V): Context / Guide feature (rich multi-scale representation).
    3. Spatial Gate & Local Depthwise Residual:
       - Computes confidence gate over cross-attended features.
       - Generates bounded residual correction delta.
    4. Residual Update:
       - Y = Act(Norm(Base + alpha * delta)), preserving main decoder signal while refining thin vessels.
    """

    def __init__(
        self,
        dim: int,
        guide_ch: int,
        num_heads: int = 4,
        attn_ds: int = 2,
        alpha: float = 0.05,
        use_mhca: bool = True,
    ):
        super().__init__()
        self.dim = int(dim)
        self.alpha = float(alpha)
        self.use_mhca = bool(use_mhca)

        self.guide_proj = ConvBNAct(guide_ch, dim, kernel_size=1)
        self.ca = EfficientCrossAttention2D(dim, num_heads=num_heads, ds=attn_ds) if self.use_mhca else None

        self.gate = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.local_residual = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
        )

        self.out_norm = nn.BatchNorm2d(dim)
        self.act = nn.GELU()

    def _align(self, x: torch.Tensor, size: tuple) -> torch.Tensor:
        if x.shape[-2:] == size:
            return x
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)

    def forward(self, feature: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
        size = feature.shape[-2:]
        guide_aligned = self.guide_proj(self._align(guide, size))

        # MHCA: Query = Decoder feature, Key/Value = Guide context
        if self.ca is not None:
            att = self.ca(query=feature, context=guide_aligned)
            base = feature + att
        else:
            base = feature

        # Gated local residual refinement
        gate = self.gate(torch.cat([base, guide_aligned], dim=1))
        delta = self.local_residual(base * gate)

        return self.act(self.out_norm(base + self.alpha * delta))


class PlainIdentityRefinement(nn.Module):
    """Identity pass-through module for ablation of GRM-Lite.
    
    When use_grm=False, this replaces ResidualGuidedRefinementLite without
    introducing any dead parameters, buffers, or side effects.
    """
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, feature: torch.Tensor, guide: torch.Tensor | None = None) -> torch.Tensor:
        return feature
