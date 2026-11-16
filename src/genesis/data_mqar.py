"""Procedural multi-query recall; answers NEVER appear in query tokens.

Independent audit code parses the serialized grammar without importing this file.
"""
from dataclasses import dataclass
import hashlib
import json
import random


@dataclass(frozen=True)
class MQARConfig:
    keys: int = 128
    values: int = 128
    noise: int = 16
    queries: int = 4

    @property
    def value_start(self):
        return 3 + self.keys

    @property
    def noise_start(self):
        return self.value_start + self.values

    @property
    def vocab_size(self):
        return self.noise_start + self.noise


def minimum_length(associations, queries, overwrite):
    return 3 * (associations + int(overwrite)) + 2 * queries


def sample(cfg: MQARConfig, length: int, associations: int, task: str, seed: int, split: str, index: int):
    if split not in ("train", "validation", "test", "smoke") or task not in ("delay", "overwrite"):
        raise ValueError("Invalid data namespace")
    if min(cfg.keys, cfg.values, cfg.noise, cfg.queries) < 1 or cfg.values < 2 or not cfg.queries <= associations <= cfg.keys:
        raise ValueError("Invalid task dimensions")
    overwrite = task == "overwrite"
    if length < minimum_length(associations, cfg.queries, overwrite):
        raise ValueError("INFEASIBLE: writes and queries do not fit")
    namespace = f"mqar-v1:{seed}:{split}:{index}:{length}:{associations}:{task}"
    rng = random.Random(int.from_bytes(hashlib.sha256(namespace.encode()).digest(), "little"))
    keys = rng.sample(range(3, cfg.value_start), associations)
    values = [rng.randrange(cfg.value_start, cfg.noise_start) for _ in keys]
    memory = dict(zip(keys, values))
    tokens, last_pos, counts = [], {}, {}
    for key, val in zip(keys, values):
        tokens.extend([1, key, val]); last_pos[key] = len(tokens) - 1; counts[key] = 1
    rewritten = None
    if overwrite:
        rewritten = rng.choice(keys)
        old = memory[rewritten]
        val = cfg.value_start + ((old - cfg.value_start + rng.randrange(1, cfg.values)) % cfg.values)
        tokens.extend([1, rewritten, val]); memory[rewritten] = val
        last_pos[rewritten] = len(tokens) - 1; counts[rewritten] += 1
        queries = [rewritten] + rng.sample([k for k in keys if k != rewritten], cfg.queries - 1)
    else:
        queries = rng.sample(keys, cfg.queries)
    rng.shuffle(queries)
    tokens.extend(rng.randrange(cfg.noise_start, cfg.vocab_size) for _ in range(length - len(tokens) - 2 * cfg.queries))
    records = []
    for key in queries:
        tokens.extend([2, key])
        position = len(tokens) - 1
        records.append({"position": position, "key": key, "target": memory[key],
                        "distance": position - last_pos[key], "overwritten": counts[key] > 1})
    assert len(tokens) == length
    digest = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
    return {"tokens": tokens, "queries": records, "length": length, "associations": associations,
            "task": task, "split": split, "index": index, "namespace": namespace, "sha256": digest}


def targets(example):
    labels = [-100] * len(example["tokens"])
    for query in example["queries"]:
        labels[query["position"]] = query["target"]
    return labels
