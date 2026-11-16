"""Canonical MQAR decoder wrapper and parameter-budget selection."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import torch
from torch import nn
from .transformer import Attention, RMSNorm, SwiGLU
from .delta_memory import DeltaMemory
from .gated_delta import GatedDeltaMemory
from .hybrid import HybridMemory

FAMILIES = ("transformer", "delta", "gated_delta", "hybrid")


@dataclass(frozen=True)
class ModelConfig:
    family: str
    vocab_size: int = 275
    width: int = 192
    layers: int = 2
    heads: int = 4
    ffn_hidden: int = 640
    window: int = 32


@dataclass
class Cache:
    position: int
    layers: list


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(cfg.width), RMSNorm(cfg.width)
        constructors = {"transformer": lambda: Attention(cfg.width, cfg.heads),
                        "delta": lambda: DeltaMemory(cfg.width, cfg.heads),
                        "gated_delta": lambda: GatedDeltaMemory(cfg.width, cfg.heads),
                        "hybrid": lambda: HybridMemory(cfg.width, cfg.heads, cfg.window)}
        self.mixer = constructors[cfg.family]()
        self.ffn = SwiGLU(cfg.width, cfg.ffn_hidden)

    def forward(self, x, state, offset, mode):
        y, state, stats = self.mixer(self.norm1(x), state, offset, mode)
        x = x + y
        return x + self.ffn(self.norm2(x)), state, stats


class MemoryLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.family not in FAMILIES or cfg.width % cfg.heads or (cfg.width // cfg.heads) % 2:
            raise ValueError("Invalid family or dimensions")
        if min(cfg.vocab_size, cfg.width, cfg.layers, cfg.ffn_hidden, cfg.window) < 1:
            raise ValueError("Positive model dimensions required")
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = RMSNorm(cfg.width)
        self.head = nn.Linear(cfg.width, cfg.vocab_size, bias=False)

    def forward(self, tokens, cache: Cache | None = None, mode="learned"):
        if tokens.ndim != 2 or tokens.shape[1] == 0:
            raise ValueError("Expected a nonempty [batch, time] tensor")
        if mode not in ("learned", "attention_only", "memory_only", "fixed_half", "no_delta_rule"):
            raise ValueError("Invalid ablation mode")
        if cache is not None and len(cache.layers) != self.cfg.layers:
            raise ValueError("Invalid layer cache")
        offset = 0 if cache is None else cache.position
        x, states, summaries = self.embedding(tokens), [], []
        for i, block in enumerate(self.blocks):
            x, state, stats = block(x, None if cache is None else cache.layers[i], offset, mode)
            states.append(state)
            if stats:
                summaries.append(stats)
        diagnostics = {k: torch.stack([s[k] for s in summaries]).mean() for k in summaries[0]} if summaries else {}
        return self.head(self.norm(x)), Cache(offset + tokens.shape[1], states), diagnostics


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def matched_configs(target=1_100_000, vocab_size=275, width=192, layers=2, heads=4, window=32):
    """Fix state width and vary active FFN width; no dummy parameters."""
    configs, counts = {}, {}
    with torch.device("meta"):
        for family in FAMILIES:
            candidates = []
            for hidden in range(32, 2049, 8):
                cfg = ModelConfig(family, vocab_size, width, layers, heads, hidden, window)
                count = parameter_count(MemoryLM(cfg))
                candidates.append((abs(count - target), hidden, count, cfg))
            _, _, count, cfg = min(candidates, key=lambda row: row[:2])
            if abs(count - target) / target > .05:
                raise ValueError(f"Cannot match {family} within 5% at fixed width")
            configs[family], counts[family] = asdict(cfg), count
    return configs, counts


def cache_bytes(cache):
    """Count unique persistent tensor storage, including convolution and KV state."""
    seen = set()
    def visit(x):
        if isinstance(x, torch.Tensor):
            storage = x.untyped_storage()
            key = (str(x.device), storage.data_ptr())
            if key in seen:
                return 0
            seen.add(key)
            return storage.nbytes()
        if isinstance(x, (tuple, list)):
            return sum(visit(v) for v in x)
        return 0
    return visit(cache.layers)
