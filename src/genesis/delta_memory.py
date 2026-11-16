"""Sequential reference delta-rule memory, independently written from equations.

Short causal QKV convolution supplies local binding context. This is not the
official full DeltaNet/GDN architecture or its optimized chunkwise kernel.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


def delta_update(state, key, value, beta, alpha=None, use_delta=True):
    decayed = state if alpha is None else state * alpha[..., None, None]
    residual = value - torch.einsum("bhvk,bhk->bhv", decayed, key) if use_delta else value
    return decayed + beta[..., None, None] * residual[..., :, None] * key[..., None, :]


class DeltaMemory(nn.Module):
    def __init__(self, width: int, heads: int, gated: bool = False, conv_size: int = 3):
        super().__init__()
        if width % heads or conv_size < 1:
            raise ValueError("Invalid delta dimensions")
        self.heads, self.dh, self.gated, self.conv_size = heads, width // heads, gated, conv_size
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.conv = nn.Conv1d(3 * width, 3 * width, conv_size, groups=3 * width, bias=False)
        self.gates = nn.Linear(width, heads * (2 if gated else 1))
        self.output_gate = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x, state=None, offset=0, mode="learned"):
        b, t, d = x.shape
        projected = self.qkv(x).transpose(1, 2)
        if state is None:
            matrix = torch.zeros(b, self.heads, self.dh, self.dh, device=x.device, dtype=torch.float32)
            history = projected.new_zeros(b, 3 * d, self.conv_size - 1)
        else:
            matrix, history = state
        joined = torch.cat((history, projected), -1)
        local = F.silu(self.conv(joined).transpose(1, 2))
        q, k, v = local.reshape(b, t, 3, self.heads, self.dh).unbind(2)
        q = F.normalize(q.float(), dim=-1, eps=1e-6)
        k = F.normalize(k.float(), dim=-1, eps=1e-6)
        v = v.float()
        gates = self.gates(x).float()
        if self.gated:
            raw_a, raw_b = gates.chunk(2, -1)
            alpha, beta = torch.sigmoid(raw_a + 4.0), torch.sigmoid(raw_b)
        else:
            alpha, beta = None, torch.sigmoid(gates)
        ys = []
        for i in range(t):
            matrix = delta_update(matrix, k[:, i], v[:, i], beta[:, i], None if alpha is None else alpha[:, i], mode != "no_delta_rule")
            ys.append(torch.einsum("bhvk,bhk->bhv", matrix, q[:, i]).reshape(b, d))
        y = torch.stack(ys, 1)
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)
        y = y.to(x.dtype) * F.silu(self.output_gate(x))
        history = joined[:, :, -(self.conv_size - 1):].clone() if self.conv_size > 1 else joined[:, :, :0].clone()
        return self.out(y), (matrix, history), {}
