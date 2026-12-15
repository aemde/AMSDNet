import torch
import torch.nn as nn
import torch.nn.functional as F


class EfficientCrossAttention2D(nn.Module):
    """2D Multi-Head Cross-Attention with spatial token downsampling (ds=4 or ds=2).
    
    Decoder feature acts as Query (Q). Multi-scale encoder features act as Key (K) and Value (V).
    Spatial downsampling shrinks sequence length to prevent GPU/CPU OOM and enable fast convergence.
    Adheres strictly to the E27 canonical implementation.
    """

    def __init__(self, dim: int, num_heads: int = 4, ds: int = 4, dropout: float = 0.0):
        super().__init__()
        self.dim = dim
        self.ds = max(1, int(ds))
        self.q_proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.k_proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.v_proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=False)
        self.out_proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.norm = nn.BatchNorm2d(dim)

    def _pool(self, x: torch.Tensor) -> torch.Tensor:
        if self.ds <= 1:
            return x
        h, w = x.shape[-2:]
        k = min(self.ds, h, w)
        return F.avg_pool2d(x, kernel_size=k, stride=k)

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        B, C, H, W = query.shape
        q = self._pool(self.q_proj(query))
        k = self._pool(self.k_proj(context))
        v = self._pool(self.v_proj(context))

        # Reshape to (Length, Batch, Dimension) for standard PyTorch MultiheadAttention
        q_seq = q.flatten(2).permute(2, 0, 1)  # (L_q, B, C)
        k_seq = k.flatten(2).permute(2, 0, 1)  # (L_k, B, C)
        v_seq = v.flatten(2).permute(2, 0, 1)  # (L_v, B, C)

        out_seq, _ = self.attn(q_seq, k_seq, v_seq, need_weights=False)
        out = out_seq.permute(1, 2, 0).contiguous().view(B, C, q.shape[2], q.shape[3])

        if out.shape[-2:] != (H, W):
            out = F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)

        return self.norm(self.out_proj(out))
