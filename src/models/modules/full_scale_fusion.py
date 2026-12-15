import torch
import torch.nn as nn
import torch.nn.functional as F
from .convnext_block import ConvBNAct

class FullScaleFusionLite(nn.Module):
    """Full-Scale Fusion Lite (FSF-Lite).
    
    Combines current scale, deeper context (upsampled), and shallower details (downsampled)
    into a unified representation using 1x1 projections and 3x3 channel compression.
    """
    def __init__(self, current_ch: int, upper_ch: int, lower_ch: int | None, out_ch: int):
        super().__init__()
        self.out_ch = int(out_ch)
        self.cur_proj = ConvBNAct(current_ch, out_ch, kernel_size=1)
        self.up_proj = ConvBNAct(upper_ch, out_ch, kernel_size=1)
        self.has_lower = lower_ch is not None and int(lower_ch) > 0
        if self.has_lower:
            self.low_proj = ConvBNAct(int(lower_ch), out_ch, kernel_size=1)
            total_in = out_ch * 3
        else:
            self.low_proj = None
            total_in = out_ch * 2
        self.fuse = ConvBNAct(total_in, out_ch, kernel_size=3)

    def forward(self, current: torch.Tensor, upper: torch.Tensor, lower: torch.Tensor | None = None) -> torch.Tensor:
        target_size = current.shape[-2:]
        cur = self.cur_proj(current)
        up = self.up_proj(F.interpolate(upper, size=target_size, mode="bilinear", align_corners=False))
        
        if self.has_lower and lower is not None:
            low = self.low_proj(F.interpolate(lower, size=target_size, mode="bilinear", align_corners=False))
            cat = torch.cat([cur, up, low], dim=1)
        else:
            cat = torch.cat([cur, up], dim=1)
            
        return self.fuse(cat)


class StandardSkipFusion(nn.Module):
    """Standard 2-scale skip fusion baseline (current + deeper context only).
    
    Used for controlled ablation to isolate the benefit of full-scale multi-level
    fusion against standard U-Net-style 2-scale skip concatenation.
    """
    def __init__(self, current_ch: int, upper_ch: int, out_ch: int):
        super().__init__()
        self.out_ch = int(out_ch)
        self.cur_proj = ConvBNAct(current_ch, out_ch, kernel_size=1)
        self.up_proj = ConvBNAct(upper_ch, out_ch, kernel_size=1)
        self.fuse = ConvBNAct(out_ch * 2, out_ch, kernel_size=3)

    def forward(self, current: torch.Tensor, upper: torch.Tensor, lower: torch.Tensor | None = None) -> torch.Tensor:
        target_size = current.shape[-2:]
        cur = self.cur_proj(current)
        up = self.up_proj(F.interpolate(upper, size=target_size, mode="bilinear", align_corners=False))
        return self.fuse(torch.cat([cur, up], dim=1))
