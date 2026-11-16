"""Reference decoder components with explicit incremental state.

SDPA dispatch is PyTorch's automatic policy; no particular fused kernel is claimed.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.up = nn.Linear(width, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        a, b = self.up(x).chunk(2, -1)
        return self.down(F.silu(a) * b)


def rope(x, offset: int):
    """Rotate adjacent coordinate pairs at absolute sequence positions."""
    d = x.shape[-1]
    if d % 2:
        raise ValueError("RoPE requires an even head dimension")
    freq = torch.exp(torch.arange(0, d, 2, device=x.device, dtype=torch.float32) * (-torch.log(torch.tensor(10000.0, device=x.device)) / d))
    angles = torch.arange(offset, offset + x.shape[-2], device=x.device, dtype=torch.float32)[:, None] * freq
    c, s = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, width: int, heads: int, window: int | None = None):
        super().__init__()
        if width % heads or (width // heads) % 2 or (window is not None and window < 1):
            raise ValueError("Invalid attention dimensions/window")
        self.heads, self.window = heads, window
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x, state=None, offset=0, mode="learned"):
        b, t, d = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        q, k = rope(q, offset), rope(k, offset)
        past = 0
        if state is not None:
            past = state[0].shape[2]
            k, v = torch.cat((state[0], k), 2), torch.cat((state[1], v), 2)
        if past == 0 and self.window is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            qi = offset + torch.arange(t, device=x.device)
            ki = offset - past + torch.arange(k.shape[2], device=x.device)
            distance = qi[:, None] - ki[None, :]
            mask = distance >= 0
            if self.window is not None:
                mask = mask & (distance < self.window)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        if self.window is None:
            cache = (k, v)
        elif self.window == 1:
            cache = (k[:, :, :0].clone(), v[:, :, :0].clone())
        else:
            # clone releases the full prefill storage behind a small cache view.
            cache = (k[:, :, -(self.window - 1):].clone(), v[:, :, -(self.window - 1):].clone())
        return self.out(y.transpose(1, 2).reshape(b, t, d)), cache, {}
