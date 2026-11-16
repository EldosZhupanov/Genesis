"""Gated variant of the shared, tested sequential delta-memory implementation."""
from .delta_memory import DeltaMemory


class GatedDeltaMemory(DeltaMemory):
    def __init__(self, width: int, heads: int):
        super().__init__(width, heads, gated=True)
