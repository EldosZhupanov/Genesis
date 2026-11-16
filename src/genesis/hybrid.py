"""Parallel local attention and gated delta reference with learned output fusion."""
import torch
from torch import nn
from .transformer import Attention
from .gated_delta import GatedDeltaMemory


class HybridMemory(nn.Module):
    def __init__(self, width: int, heads: int, window: int):
        super().__init__()
        self.attention = Attention(width, heads, window)
        self.memory = GatedDeltaMemory(width, heads)
        self.fuse = nn.Linear(2 * width, width)

    def forward(self, x, state=None, offset=0, mode="learned"):
        a_state, m_state = (None, None) if state is None else state
        a, a_state, _ = self.attention(x, a_state, offset)
        m, m_state, _ = self.memory(x, m_state, offset, mode)
        gate = torch.sigmoid(self.fuse(torch.cat((a, m), -1)))
        if mode == "attention_only":
            y = a
        elif mode == "memory_only":
            y = m
        elif mode == "fixed_half":
            y = 0.5 * (a + m)
        else:
            y = gate * a + (1 - gate) * m
        # Detached device scalars: no GPU synchronization in the forward loop.
        stats = {"memory_gate_mean": (1 - gate).detach().mean(),
                 "weighted_attention_norm": (gate * a).detach().square().mean().sqrt(),
                 "weighted_memory_norm": ((1 - gate) * m).detach().square().mean().sqrt(),
                 "memory_gate_below_0_1": ((1 - gate) < .1).float().detach().mean(),
                 "memory_gate_above_0_9": ((1 - gate) > .9).float().detach().mean()}
        return y, (a_state, m_state), stats
