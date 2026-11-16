"""Single-query associative recall; explicit writes, disjoint noise vocabulary.

Each sample has unique keys with fresh independent values, followed by noise,
then QUERY, key. Values are categorical symbols, not decimal number strings.
No label tensor is passed to a model. A dictionary is an exact task oracle.
"""
from dataclasses import dataclass
import hashlib
import random
import torch


@dataclass(frozen=True)
class Task:
    keys: int = 16
    values: int = 32
    noise: int = 16
    pairs: int = 4

    def __post_init__(self):
        if min(self.keys, self.values, self.noise, self.pairs) < 1 or self.pairs > self.keys:
            raise ValueError("positive sizes and pairs <= keys required")

    @property
    def vocab(self):
        return 2 + self.keys + self.values + self.noise

    @property
    def value_start(self):
        return 2 + self.keys

    @property
    def noise_start(self):
        return self.value_start + self.values


def split_seed(seed: int, split: str, index: int) -> int:
    # Stable stream identity; independent of Python's randomized hash().
    return int.from_bytes(hashlib.sha256(f"{seed}:{split}:{index}".encode()).digest()[:8], 'little')


def sample(task: Task, length: int, seed: int, split: str, index: int):
    if length < 3 * task.pairs + 2:
        raise ValueError("length too short for write triples and query")
    rng = random.Random(split_seed(seed, split, index))
    keys = rng.sample(range(task.keys), task.pairs)
    values = [rng.randrange(task.values) for _ in keys]
    tokens = []
    for k, v in zip(keys, values):
        tokens += [0, 2+k, task.value_start+v]  # WRITE, key, value
    chosen = rng.randrange(task.pairs)
    tokens += [rng.randrange(task.noise_start, task.vocab)
               for _ in range(length - len(tokens) - 2)]
    tokens += [1, 2+keys[chosen]]  # QUERY, key; no answer token
    return tokens, values[chosen]


def oracle(tokens, task: Task):
    """Independent grammar parser, including last-write-wins for audit fixtures."""
    memory = {}
    i = 0
    while i < len(tokens):
        token = int(tokens[i])
        if token == 0:
            if i+2 >= len(tokens):
                raise ValueError("truncated write")
            k, v = int(tokens[i+1]), int(tokens[i+2])
            if not (2 <= k < task.value_start and task.value_start <= v < task.noise_start):
                raise ValueError("invalid write")
            memory[k] = v-task.value_start
            i += 3
        elif token == 1:
            if i+2 != len(tokens) or int(tokens[i+1]) not in memory:
                raise ValueError("invalid final query")
            return memory[int(tokens[i+1])]
        elif task.noise_start <= token < task.vocab:
            i += 1
        else:
            raise ValueError("invalid token")
    raise ValueError("missing query")


def batch(task, length, seed, split, start, size):
    examples = [sample(task, length, seed, split, start+i) for i in range(size)]
    return (torch.tensor([x for x, _ in examples], dtype=torch.long),
            torch.tensor([y for _, y in examples], dtype=torch.long))
