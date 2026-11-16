"""Associative Recall with Key Overwrites and Independent Train/Val/Test Streams.

Supports:
1. Disjoint RNG streams ('train', 'val', 'test') derived via SHA-256.
2. Configurable key overwrites (testing last-write-wins delta memory updates).
3. Shuffled-query negative control (testing whether accuracy comes from true
   query-key lookup vs. marginal value guessing).
4. Independent grammar oracle parser that verifies every generated sequence.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random
from typing import List, Tuple

import torch


@dataclass(frozen=True)
class OverwriteRecallTask:
    keys: int = 16
    values: int = 32
    noise: int = 16
    pairs: int = 4
    overwrites: int = 1  # number of key re-writes after initial bindings

    def __post_init__(self) -> None:
        if min(self.keys, self.values, self.noise, self.pairs) < 1 or self.pairs > self.keys:
            raise ValueError("Positive sizes and pairs <= keys required")
        if self.overwrites < 0:
            raise ValueError("overwrites must be non-negative")

    @property
    def vocab(self) -> int:
        return 2 + self.keys + self.values + self.noise

    @property
    def value_start(self) -> int:
        return 2 + self.keys

    @property
    def noise_start(self) -> int:
        return self.value_start + self.values

    @property
    def min_length(self) -> int:
        return 3 * (self.pairs + self.overwrites) + 2


def _stream_seed(seed: int, split: str, index: int) -> int:
    digest = hashlib.sha256(f"exp001:{seed}:{split}:{index}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def generate_sample(
    task: OverwriteRecallTask,
    length: int,
    seed: int,
    split: str,
    index: int,
    shuffle_query_control: bool = False,
) -> Tuple[List[int], int]:
    """Generates one sequence [WRITE k v ... noise ... WRITE k v_new ... QUERY k_q]."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"Invalid split '{split}': must be 'train', 'val', or 'test'")
    if length < task.min_length:
        raise ValueError(f"length {length} < min_length {task.min_length}")

    rng = random.Random(_stream_seed(seed, split, index))
    chosen_keys = rng.sample(range(task.keys), task.pairs)
    initial_vals = [rng.randrange(task.values) for _ in chosen_keys]

    state_map = dict(zip(chosen_keys, initial_vals))
    writes: List[Tuple[int, int]] = list(zip(chosen_keys, initial_vals))

    # Overwrite a subset of keys with distinct new values (last-write-wins)
    for _ in range(task.overwrites):
        k_ov = rng.choice(chosen_keys)
        old_v = state_map[k_ov]
        candidates = [v for v in range(task.values) if v != old_v]
        new_v = rng.choice(candidates) if candidates else old_v
        state_map[k_ov] = new_v
        writes.append((k_ov, new_v))

    tokens: List[int] = []
    for k, v in writes:
        tokens.extend([0, 2 + k, task.value_start + v])

    query_key = rng.choice(chosen_keys)
    target_val = state_map[query_key]

    noise_len = length - len(tokens) - 2
    tokens.extend(rng.randrange(task.noise_start, task.vocab) for _ in range(noise_len))

    if shuffle_query_control:
        # Hostile control: replace queried key token with a different written key
        other_keys = [k for k in chosen_keys if k != query_key]
        emitted_key = rng.choice(other_keys) if other_keys else query_key
    else:
        emitted_key = query_key

    tokens.extend([1, 2 + emitted_key])
    return tokens, target_val


def verify_oracle_label(tokens: List[int], task: OverwriteRecallTask) -> int:
    """Independent deterministic parser implementing last-write-wins semantics."""
    memory = {}
    i = 0
    n = len(tokens)
    while i < n:
        tok = int(tokens[i])
        if tok == 0:
            if i + 2 >= n:
                raise ValueError("Truncated WRITE triple")
            k, v = int(tokens[i + 1]), int(tokens[i + 2])
            if not (2 <= k < task.value_start and task.value_start <= v < task.noise_start):
                raise ValueError("Out-of-range key or value token in WRITE")
            memory[k] = v - task.value_start
            i += 3
        elif tok == 1:
            if i + 2 != n:
                raise ValueError("QUERY must be the final two tokens")
            q_key = int(tokens[i + 1])
            if q_key not in memory:
                raise ValueError("Queried key was never written")
            return memory[q_key]
        elif task.noise_start <= tok < task.vocab:
            i += 1
        else:
            raise ValueError(f"Unexpected token {tok} at position {i}")
    raise ValueError("Missing final QUERY token")


def generate_batch(
    task: OverwriteRecallTask,
    length: int,
    seed: int,
    split: str,
    start_index: int,
    batch_size: int,
    shuffle_query_control: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    samples = [
        generate_sample(
            task,
            length,
            seed,
            split,
            start_index + i,
            shuffle_query_control=shuffle_query_control,
        )
        for i in range(batch_size)
    ]
    x = torch.tensor([s[0] for s in samples], dtype=torch.long)
    y = torch.tensor([s[1] for s in samples], dtype=torch.long)
    return x, y
