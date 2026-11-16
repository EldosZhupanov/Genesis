"""EXP-001 Canonical Models: Causal Transformer, GRU, Gated DeltaNet, and Hybrid.

Engineering transparency rules:
1. GatedDeltaNetBlock implements the exact canonical recurrence from Yang et al.
   (ICLR 2025, arXiv:2412.06464):
       S_t = S_{t-1} * (alpha_t * (I - beta_t * k_t * k_t^T)) + beta_t * v_t * k_t^T
           = alpha_t * S_{t-1} - alpha_t * beta_t * (S_{t-1} k_t) k_t^T + beta_t * v_t * k_t^T
2. Local causal window attention uses an explicit causal mask in PyTorch SDPA.
   It is a mathematical reference for window semantics, NOT a custom sparse CUDA kernel.
3. HybridTransformerGDNBlock evaluates both branches and blends/ablates them.
   Train-time and eval-time ablations ('learned', 'fixed_half', 'attention_only',
   'gdn_only', 'no_delta_rule') are supported directly in the model.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
from torch import nn
from torch.nn import functional as F

EXP001_FAMILIES = (
    "causal_transformer",
    "gru",
    "gated_deltanet",
    "hybrid_transformer_gdn",
)

HYBRID_ABLATIONS = (
    "learned",
    "fixed_half",
    "attention_only",
    "gdn_only",
    "no_delta_rule",
)


def gated_delta_step(
    state: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    alpha_t: torch.Tensor,
    beta_t: torch.Tensor,
    use_delta_rule: bool = True,
) -> torch.Tensor:
    """Single canonical Gated DeltaNet state update step.

    Args:
        state:   [B, H, d_v, d_k] previous fast-weight matrix S_{t-1}
        k_t:     [B, H, d_k] L2-normalized key vector at step t
        v_t:     [B, H, d_v] value vector at step t
        alpha_t: [B, H] scalar decay/retention gate in (0, 1)
        beta_t:  [B, H] scalar write/erase step size in (0, 1)
        use_delta_rule: if True, subtracts predicted (alpha_t * S_{t-1}) k_t before writing v_t.
                        if False, performs pure additive gated write (ablation control).
    Returns:
        Updated state S_t of shape [B, H, d_v, d_k].
    """
    decayed = alpha_t.unsqueeze(-1).unsqueeze(-1) * state
    if use_delta_rule:
        pred_v = torch.einsum("bhvk,bhk->bhv", decayed, k_t)
        effective_v = v_t - pred_v
    else:
        effective_v = v_t
    write_term = torch.einsum("bh,bhv,bhk->bhvk", beta_t, effective_v, k_t)
    return decayed + write_term


class CausalTransformerBlock(nn.Module):
    """Causal Multi-Head Self-Attention block (full or local sliding window)."""

    def __init__(self, width: int, heads: int, window: Optional[int] = None) -> None:
        super().__init__()
        if width % heads != 0:
            raise ValueError("width must be divisible by heads")
        self.width = width
        self.heads = heads
        self.window = window
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        dh = d // self.heads
        q, k, v = (
            self.qkv(self.norm1(x))
            .reshape(b, t, 3, self.heads, dh)
            .permute(2, 0, 3, 1, 4)
        )
        if self.window is None:
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        else:
            pos = torch.arange(t, device=x.device)
            delta = pos[:, None] - pos[None, :]
            mask = (delta >= 0) & (delta < self.window)
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
        x = x + self.out(attn_out.transpose(1, 2).reshape(b, t, d))
        return x + self.ffn(self.norm2(x))


class GRURecurrentBlock(nn.Module):
    """Residual GRU block with fresh zero state per independent sequence."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.gru = nn.GRU(width, width, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.gru(self.norm1(x))
        x = x + y
        return x + self.ffn(self.norm2(x))


class GatedDeltaNetBlock(nn.Module):
    """Canonical Gated DeltaNet block with input-dependent alpha_t and beta_t gates."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if width % heads != 0:
            raise ValueError("width must be divisible by heads")
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.gates = nn.Linear(width, 2 * heads)  # alpha (decay) and beta (write step)
        self.out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )

    def forward(self, x: torch.Tensor, use_delta_rule: bool = True) -> torch.Tensor:
        b, t, d = x.shape
        h, dh = self.heads, self.head_dim
        u = self.norm1(x)
        q, k, v = self.qkv(u).reshape(b, t, 3, h, dh).unbind(dim=2)
        k = F.normalize(k, p=2.0, dim=-1, eps=1e-6)
        q = q / math.sqrt(dh)

        raw_alpha, raw_beta = self.gates(u).chunk(2, dim=-1)
        alpha = torch.sigmoid(raw_alpha + 2.0)  # bias toward retention at init
        beta = torch.sigmoid(raw_beta)

        state = torch.zeros(b, h, dh, dh, device=x.device, dtype=x.dtype)
        outputs = []
        for step in range(t):
            state = gated_delta_step(
                state,
                k[:, step],
                v[:, step],
                alpha[:, step],
                beta[:, step],
                use_delta_rule=use_delta_rule,
            )
            y_step = torch.einsum("bhvk,bhk->bhv", state, q[:, step])
            outputs.append(y_step.reshape(b, d))

        x = x + self.out(torch.stack(outputs, dim=1))
        return x + self.ffn(self.norm2(x))


class HybridTransformerGDNBlock(nn.Module):
    """Hybrid block combining Local Causal Self-Attention and Gated DeltaNet."""

    def __init__(self, width: int, heads: int, window: int) -> None:
        super().__init__()
        self.attn_branch = CausalTransformerBlock(width, heads, window=window)
        self.gdn_branch = GatedDeltaNetBlock(width, heads)
        self.gate_proj = nn.Linear(2 * width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, x: torch.Tensor, ablation: str = "learned") -> torch.Tensor:
        if ablation not in HYBRID_ABLATIONS:
            raise ValueError(f"Unsupported hybrid ablation: {ablation}")
        use_delta = ablation != "no_delta_rule"
        a_out = self.attn_branch(x)
        m_out = self.gdn_branch(x, use_delta_rule=use_delta)

        if ablation == "attention_only":
            return self.norm(a_out)
        if ablation == "gdn_only":
            return self.norm(m_out)
        if ablation == "fixed_half":
            gate = 0.5
        else:
            gate = torch.sigmoid(self.gate_proj(torch.cat([a_out, m_out], dim=-1)))
        return self.norm(gate * a_out + (1.0 - gate) * m_out)


class EXP001RecallModel(nn.Module):
    """Unified wrapper for the 4 EXP-001 architectures."""

    def __init__(
        self,
        family: str,
        vocab_size: int,
        num_values: int,
        width: int = 64,
        layers: int = 2,
        heads: int = 4,
        window: int = 32,
        ablation: str = "learned",
    ) -> None:
        super().__init__()
        if family not in EXP001_FAMILIES:
            raise ValueError(f"Unknown family: {family}")
        if width < 4 or width % heads != 0 or layers < 1 or window < 1:
            raise ValueError("Invalid architecture dimensions")
        if ablation not in HYBRID_ABLATIONS:
            raise ValueError(f"Unknown ablation: {ablation}")

        self.family = family
        self.width = width
        self.layers = layers
        self.heads = heads
        self.window = window
        self.ablation = ablation

        self.embedding = nn.Embedding(vocab_size, width)
        builders = {
            "causal_transformer": lambda: CausalTransformerBlock(width, heads, window=None),
            "gru": lambda: GRURecurrentBlock(width),
            "gated_deltanet": lambda: GatedDeltaNetBlock(width, heads),
            "hybrid_transformer_gdn": lambda: HybridTransformerGDNBlock(width, heads, window),
        }
        self.blocks = nn.ModuleList([builders[family]() for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Linear(width, num_values)

    def encode(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 2 or tokens.shape[1] < 1:
            raise ValueError("Expected 2D token tensor [batch, seq_len]")
        x = self.embedding(tokens)
        if self.family in ("causal_transformer", "hybrid_transformer_gdn"):
            t = tokens.shape[1]
            pos = torch.arange(t, device=x.device, dtype=x.dtype)[:, None]
            freq = torch.exp(
                torch.arange(0, self.width, 2, device=x.device, dtype=x.dtype)
                * (-math.log(10000.0) / self.width)
            )
            pe = torch.zeros((t, self.width), device=x.device, dtype=x.dtype)
            pe[:, 0::2] = torch.sin(pos * freq)
            pe[:, 1::2] = torch.cos(pos * freq)
            x = x + pe

        for block in self.blocks:
            if self.family == "hybrid_transformer_gdn":
                x = block(x, ablation=self.ablation)
            elif self.family == "gated_deltanet" and self.ablation == "no_delta_rule":
                x = block(x, use_delta_rule=False)
            else:
                x = block(x)
        return self.norm(x)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.readout(self.encode(tokens)[:, -1])


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def match_exp001_widths(
    vocab_size: int,
    num_values: int,
    target_parameters: int,
    layers: int = 2,
    heads: int = 4,
    window: int = 32,
) -> Dict[str, Dict[str, float]]:
    """Selects model width per family to match target trainable parameter count."""
    matched: Dict[str, Dict[str, float]] = {}
    with torch.device("meta"):
        for family in EXP001_FAMILIES:
            candidates = []
            for width in range(16, 1025, 4):
                m = EXP001RecallModel(
                    family=family,
                    vocab_size=vocab_size,
                    num_values=num_values,
                    width=width,
                    layers=layers,
                    heads=heads,
                    window=window,
                )
                count = parameter_count(m)
                candidates.append((abs(count - target_parameters), width, count))
            _, best_width, best_count = min(candidates)
            matched[family] = {
                "width": best_width,
                "parameters": best_count,
                "relative_error": abs(best_count - target_parameters) / target_parameters,
            }
    return matched


def theoretical_stream_state_bytes(
    family: str,
    seq_len: int,
    width: int,
    layers: int,
    heads: int,
    window: int,
    bytes_per_element: int = 2,
) -> Dict[str, object]:
    """Computes theoretical per-sequence streaming state size (not measured VRAM).

    Explicitly separates KV-cache elements and fast-weight matrix elements.
    """
    dh = width // heads
    if family == "causal_transformer":
        kv_elems = layers * 2 * seq_len * width
        fast_elems = 0
    elif family == "gru":
        kv_elems = 0
        fast_elems = layers * width
    elif family == "gated_deltanet":
        kv_elems = 0
        fast_elems = layers * heads * dh * dh
    elif family == "hybrid_transformer_gdn":
        eff_w = min(seq_len, window)
        kv_elems = layers * 2 * eff_w * width
        fast_elems = layers * heads * dh * dh
    else:
        raise ValueError(f"Unknown family: {family}")

    total_bytes = (kv_elems + fast_elems) * bytes_per_element
    return {
        "family": family,
        "seq_len": seq_len,
        "kv_cache_elements": kv_elems,
        "fast_state_elements": fast_elems,
        "total_state_bytes": total_bytes,
        "scope": "Theoretical streaming state only; excludes weights, activations, and dense masks",
    }
