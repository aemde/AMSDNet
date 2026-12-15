"""Experimental decoder-guided, gated local window cross-attention.

This module is NOT a reproduction of historical E27 MHCA. It is a candidate
architecture for controlled validation experiments only.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class GatedWindowCrossAttention2D(nn.Module):
    """Q from a decoder feature; K,V from encoder skip at the same scale.

    Non-overlapping windows avoid full-image N^2 attention. Padded pixels are
    masked from K/V so irregular feature shapes are supported. A small
    learnable residual scale preserves the original skip as an identity path.
    """

    def __init__(self, skip_channels: int, decoder_channels: int,
                 heads: int = 4, window_size: int = 8,
                 gamma_init: float = 0.01):
        super().__init__()
        c = int(skip_channels)
        if c < 1 or c % heads:
            raise ValueError("skip_channels must be positive and divisible by heads")
        if int(window_size) < 1:
            raise ValueError("window_size must be positive")
        self.channels = c
        self.heads = int(heads)
        self.window_size = int(window_size)
        self.decoder_proj = nn.Conv2d(decoder_channels, c, 1, bias=False)
        self.q_proj = nn.Conv2d(c, c, 1, bias=False)
        self.k_proj = nn.Conv2d(c, c, 1, bias=False)
        self.v_proj = nn.Conv2d(c, c, 1, bias=False)
        self.out_proj = nn.Conv2d(c, c, 1, bias=False)
        width = max(8, c // 4)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(c * 2, width, 1), nn.GELU(),
            nn.Conv2d(width, 1, 1), nn.Sigmoid()
        )
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))

    def _windowize(self, x: torch.Tensor):
        b, c, hp, wp = x.shape
        win = self.window_size
        nh, nw = hp // win, wp // win
        # B, C, Nh, Win, Nw, Win -> B*Nh*Nw, Win*Win, C
        return (x.reshape(b, c, nh, win, nw, win)
                 .permute(0, 2, 4, 3, 5, 1)
                 .reshape(b * nh * nw, win * win, c))

    def _unwindowize(self, x: torch.Tensor, b: int, hp: int, wp: int):
        win = self.window_size
        nh, nw = hp // win, wp // win
        return (x.reshape(b, nh, nw, win, win, self.channels)
                 .permute(0, 5, 1, 3, 2, 4)
                 .reshape(b, self.channels, hp, wp))

    def forward(self, decoder: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if skip.ndim != 4 or decoder.ndim != 4:
            raise ValueError("decoder and skip must have shape [B,C,H,W]")
        if decoder.size(0) != skip.size(0) or skip.size(1) != self.channels:
            raise ValueError("incompatible decoder/skip batch size or channels")
        b, c, h, w = skip.shape
        decoder = F.interpolate(decoder, size=(h, w), mode="bilinear", align_corners=False)
        decoder = self.decoder_proj(decoder)

        win = self.window_size
        pad_h = (-h) % win
        pad_w = (-w) % win
        q = F.pad(self.q_proj(decoder), (0, pad_w, 0, pad_h))
        k = F.pad(self.k_proj(skip), (0, pad_w, 0, pad_h))
        v = F.pad(self.v_proj(skip), (0, pad_w, 0, pad_h))
        hp, wp = q.shape[-2:]
        n = win * win
        hd = c // self.heads

        def make_heads(x):
            return self._windowize(x).reshape(-1, n, self.heads, hd).transpose(1, 2)

        qw, kw, vw = make_heads(q), make_heads(k), make_heads(v)

        # Mask padded keys so border windows never attend to artificial zeros.
        valid = torch.ones((b, 1, h, w), device=skip.device, dtype=torch.float32)
        valid = F.pad(valid, (0, pad_w, 0, pad_h))
        key_valid = self._windowize(valid).squeeze(-1).bool()
        key_mask = key_valid[:, None, None, :]  # [B*num_windows, 1, 1, N]
        out = F.scaled_dot_product_attention(qw, kw, vw, attn_mask=key_mask,
                                              dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).contiguous().reshape(-1, n, c)
        out = self._unwindowize(out, b, hp, wp)[:, :, :h, :w]
        out = self.out_proj(out)
        gate = self.spatial_gate(torch.cat((decoder, skip), dim=1))
        return skip + self.gamma * gate * out
