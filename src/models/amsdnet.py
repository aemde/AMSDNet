import torch
import torch.nn as nn
import torch.nn.functional as F
from .modules.convnext_block import ConvBNAct, ConvNeXtLiteBlock, ResidualConv
from .modules.cross_attention import EfficientCrossAttention2D
from .modules.gated_window_cross_attention import GatedWindowCrossAttention2D
from .modules.full_scale_fusion import FullScaleFusionLite, StandardSkipFusion
from .modules.residual_refinement import ResidualGuidedRefinementLite, PlainIdentityRefinement


class AMSDNet(nn.Module):
    """AMSD-Net (E27-vNext Candidate): Adaptive Multi-Scale Decoder Network.
    
    Architectural Contract:
    - ConvNeXt-Lite Encoder (4 Stages, inverted bottlenecks, 7x7 depthwise convolutions)
    - Full-Scale Fusion Lite (FSF-Lite) across decoder stages
    - Guided Residual Module Lite (GRM-Lite) with internal Multi-Head Cross-Attention (MHCA)
    - Deep Supervision multi-scale auxiliary heads (out1, out2, out3)
    
    Ablation Toggles (Zero Dead Weights):
    - convnext_lite: bool = True (if False, uses standard 3x3 ConvBNAct stages)
    - use_fsf: bool = True (if False, uses Standard 2-scale skip fusion)
    - use_grm: bool = True (if False, uses PlainIdentityRefinement)
    - use_mhca: bool = True (if False, disables internal MHCA inside GRM-Lite -> Model A0)
    - deep_supervision: bool = True (if False, omits auxiliary heads head2/head3)
    """

    def __init__(
        self,
        in_channels: int = 3,
        n_classes: int = 1,
        base_c: int = 48,
        depths: tuple = (1, 1, 2, 1),
        kernel_size: int = 7,
        attn_heads: int = 4,
        attn_ds: int = 2,
        grm_alpha: float = 0.05,
        use_mhca: bool = True,
        use_fsf: bool = True,
        use_grm: bool = True,
        convnext_lite: bool = True,
        deep_supervision: bool = True,
        attention_mode: str | None = None,
        gwca_stages: tuple = (3,),
        gwca_window_size: int = 8,
        gwca_gamma_init: float = 0.01,
    ):
        super().__init__()
        c = int(base_c)
        self.convnext_lite = bool(convnext_lite)
        self.use_fsf = bool(use_fsf)
        self.use_grm = bool(use_grm)
        self.deep_supervision = bool(deep_supervision)
        self.use_mhca = bool(use_mhca)

        # Backward-compatible: omitted mode means legacy behavior if use_mhca is True.
        mode = attention_mode or ("legacy" if self.use_mhca else "none")
        if mode not in {"legacy", "none", "gwca"}:
            raise ValueError(f"Unknown attention_mode: {mode}")
        self.attention_mode = mode
        if mode == "gwca":
            selected = tuple(int(stage) for stage in gwca_stages)
            if not selected or len(selected) != len(set(selected)) or not set(selected) <= {1, 2, 3}:
                raise ValueError("gwca_stages must be distinct stages from [1,2,3]")
            self.gwca_stages = selected
        else:
            self.gwca_stages = ()

        def make_stage(ch: int, depth: int) -> nn.Sequential:
            if self.convnext_lite:
                return nn.Sequential(*[ConvNeXtLiteBlock(ch, kernel_size=kernel_size) for _ in range(depth)])
            else:
                return nn.Sequential(*[ConvBNAct(ch, ch, kernel_size=3) for _ in range(depth)])

        # Encoder
        self.enc1 = nn.Sequential(ConvBNAct(in_channels, c, kernel_size=kernel_size if self.convnext_lite else 3), make_stage(c, depths[0]))
        self.enc1_skip = ConvBNAct(in_channels, c, kernel_size=kernel_size if self.convnext_lite else 3)
        self.inj1 = ConvBNAct(in_channels, c, kernel_size=3)

        self.down2 = nn.Sequential(nn.Conv2d(c * 2, c * 2, 2, stride=2, bias=False), make_stage(c * 2, depths[1]))
        self.inj2 = ConvBNAct(in_channels, c * 2, kernel_size=3)

        self.down3 = nn.Sequential(nn.Conv2d(c * 4, c * 4, 2, stride=2, bias=False), make_stage(c * 4, depths[2]))
        self.inj3 = ConvBNAct(in_channels, c * 4, kernel_size=3)

        self.down4 = nn.Sequential(nn.Conv2d(c * 8, c * 8, 2, stride=2, bias=False), make_stage(c * 8, depths[3]))

        # Decoder Fusion (FSF-Lite or Standard 2-scale skip)
        if self.use_fsf:
            self.fsf3 = FullScaleFusionLite(current_ch=c * 8, upper_ch=c * 8, lower_ch=c * 4, out_ch=c * 8)
            self.fsf2 = FullScaleFusionLite(current_ch=c * 4, upper_ch=c * 4, lower_ch=c * 2, out_ch=c * 4)
            self.fsf1 = FullScaleFusionLite(current_ch=c * 2, upper_ch=c * 2, lower_ch=c, out_ch=c * 2)
            self.low1 = ConvBNAct(in_channels, c, kernel_size=3)
        else:
            self.fsf3 = StandardSkipFusion(current_ch=c * 8, upper_ch=c * 8, out_ch=c * 8)
            self.fsf2 = StandardSkipFusion(current_ch=c * 4, upper_ch=c * 4, out_ch=c * 4)
            self.fsf1 = StandardSkipFusion(current_ch=c * 2, upper_ch=c * 2, out_ch=c * 2)
            self.low1 = None

        # Decoder Refinement: GRM-Lite (with internal MHCA) or Plain Identity
        if self.use_grm:
            self.grm3 = ResidualGuidedRefinementLite(
                dim=c * 8, guide_ch=c * 8, num_heads=attn_heads, attn_ds=attn_ds, alpha=grm_alpha, use_mhca=(mode == "legacy" and self.use_mhca)
            )
            self.grm2 = ResidualGuidedRefinementLite(
                dim=c * 4, guide_ch=c * 4, num_heads=attn_heads, attn_ds=attn_ds, alpha=grm_alpha, use_mhca=(mode == "legacy" and self.use_mhca)
            )
            self.grm1 = ResidualGuidedRefinementLite(
                dim=c * 2, guide_ch=c * 2, num_heads=attn_heads, attn_ds=attn_ds, alpha=grm_alpha, use_mhca=(mode == "legacy" and self.use_mhca)
            )
        else:
            self.grm3 = PlainIdentityRefinement()
            self.grm2 = PlainIdentityRefinement()
            self.grm1 = PlainIdentityRefinement()

        # Optional GWCA (experimental)
        self.gwca3 = GatedWindowCrossAttention2D(c*8, c*8, attn_heads, gwca_window_size, gwca_gamma_init) if 3 in self.gwca_stages else None
        self.gwca2 = GatedWindowCrossAttention2D(c*4, c*4, attn_heads, gwca_window_size, gwca_gamma_init) if 2 in self.gwca_stages else None
        self.gwca1 = GatedWindowCrossAttention2D(c*2, c*2, attn_heads, gwca_window_size, gwca_gamma_init) if 1 in self.gwca_stages else None

        # Decoder Upsampling
        self.up3 = ResidualConv(c * 8, c * 4)
        self.up2 = ResidualConv(c * 4, c * 2)
        self.up1 = ResidualConv(c * 2, c)

        # Output Heads
        self.head1 = nn.Conv2d(c, n_classes, 1)
        if self.deep_supervision:
            self.head3 = nn.Conv2d(c * 4, n_classes, 1)
            self.head2 = nn.Conv2d(c * 2, n_classes, 1)
        else:
            self.head3 = None
            self.head2 = None

    def forward(self, x: torch.Tensor):
        b, _, h, w = x.shape
        x2 = F.interpolate(x, size=(h // 2, w // 2), mode="bilinear", align_corners=False)
        x4 = F.interpolate(x, size=(h // 4, w // 4), mode="bilinear", align_corners=False)

        # Stage 1 Encoder
        e1 = self.enc1(x) + self.enc1_skip(x)
        d1 = torch.cat([self.inj1(x), e1], dim=1)        # 2C, H

        # Stage 2 Encoder
        e2 = self.down2(d1)
        d2 = torch.cat([self.inj2(x2), e2], dim=1)       # 4C, H/2

        # Stage 3 Encoder
        e3 = self.down3(d2)
        d3 = torch.cat([self.inj3(x4), e3], dim=1)       # 8C, H/4

        # Stage 4 Bottleneck
        b4 = self.down4(d3)                             # 8C, H/8

        # Decoder Stage 3: Fusion -> Refinement (GRM-Lite with internal MHCA) -> Up3
        d3_selected = self.gwca3(b4, d3) if self.gwca3 is not None else d3
        f3 = self.fsf3(d3_selected, b4, d2)
        r3 = self.grm3(feature=f3, guide=b4)
        u3 = self.up3(r3)                               # 4C, H/4

        # Decoder Stage 2: Fusion -> Refinement (GRM-Lite with internal MHCA) -> Up2
        d2_selected = self.gwca2(u3, d2) if self.gwca2 is not None else d2
        f2 = self.fsf2(d2_selected, u3, d1)
        r2 = self.grm2(feature=f2, guide=u3)
        u2 = self.up2(r2)                               # 2C, H/2

        # Decoder Stage 1: Fusion -> Refinement (GRM-Lite with internal MHCA) -> Up1
        low1 = self.low1(x) if self.low1 is not None else None
        d1_selected = self.gwca1(u2, d1) if self.gwca1 is not None else d1
        f1 = self.fsf1(d1_selected, u2, low1)
        r1 = self.grm1(feature=f1, guide=u2)
        u1 = self.up1(r1)                               # C, H

        # Primary Head Output
        out1 = self.head1(u1)
        if not self.deep_supervision or not self.training:
            return out1

        # Deep Supervision Auxiliary Outputs
        out2 = self.head2(F.interpolate(u2, size=(h, w), mode="bilinear", align_corners=False))
        out3 = self.head3(F.interpolate(u3, size=(h, w), mode="bilinear", align_corners=False))
        return out1, out2, out3

    @classmethod
    def m2_lite(cls, **kwargs) -> "AMSDNet":
        """Instantiate the canonical proposed AMSD-Net (M2 Lite, 10,619,382 params, use_mhca=False)."""
        defaults = dict(
            in_channels=3,
            n_classes=1,
            base_c=48,
            depths=(1, 1, 2, 1),
            kernel_size=7,
            attn_heads=4,
            attn_ds=2,
            grm_alpha=0.05,
            use_mhca=False,
            use_fsf=True,
            use_grm=True,
            convnext_lite=True,
            deep_supervision=True,
        )
        defaults.update(kwargs)
        return cls(**defaults)


def build_amsdnet_m2_lite(**kwargs) -> AMSDNet:
    """Factory helper for the canonical proposed AMSD-Net (config ID: M2_plus_fsf_grm_no_mhca / M2 Lite)."""
    return AMSDNet.m2_lite(**kwargs)


# Explicit Candidate and Compatibility Aliases
AMSDNet_M2_Lite = AMSDNet.m2_lite
AMSDNet_E27_vNext = AMSDNet
AMSDNet_E27 = AMSDNet
AMSDNetV2_E27 = AMSDNet
