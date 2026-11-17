"""EXP-003 topology/data feasibility only. No torch import or neural training.

Canonical token grammar stays compatible with the frozen EXP-001 Transformer:
WRITE=1, QUERY=2, keys=3..7, values=131..135, noise=259..274, vocabulary275.
All generated corpora are exposed DESIGN FIXTURES, never a sealed final test.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
from datetime import datetime, timezone
from itertools import combinations, permutations, product
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

import networkx as nx
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
LAYOUTS = (((0, 6), (24, 30)), ((3, 12), (22, 28)))
OVERWRITE_LAYOUTS = (((0, 6, 12), (24, 30)), ((2, 9, 15), (22, 28)))
LENGTH, KEY0, VALUE0, NOISE0 = 32, 3, 131, 259


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def rng(seed, namespace):
    return random.Random(int(digest(["EXP003-Q1-DESIGN-v1", seed, namespace]), 16))


@dataclass(frozen=True)
class GraphSpec:
    name: str
    nk: int
    nv: int
    edges: tuple[tuple[int, int], ...]

    def __post_init__(self):
        if self.nk < 1 or self.nv < 1 or len(set(self.edges)) != len(self.edges):
            raise ValueError("Invalid graph dimensions or duplicate edges")
        if any(not (0 <= k < self.nk and 0 <= v < self.nv) for k, v in self.edges):
            raise ValueError("Endpoint outside bipartition")


def graph(spec):
    g = nx.Graph()
    g.add_nodes_from((("k", i) for i in range(spec.nk)), part=0)
    g.add_nodes_from((("v", i) for i in range(spec.nv)), part=1)
    g.add_edges_from((("k", k), ("v", v)) for k, v in spec.edges)
    return g


def isomorphic(a, b, preserve_parts=True):
    match = nx.algorithms.isomorphism.categorical_node_match("part", None) if preserve_parts else None
    return nx.is_isomorphic(graph(a), graph(b), node_match=match)


def constructions():
    universe = set(product(range(5), repeat=2))
    c10 = {(i, j) for i in range(5) for j in (i, (i + 1) % 5)}
    c4_c6 = set(product(range(2), repeat=2)) | {
        (i, 2 + (i - 2 + z) % 3) for i in range(2, 5) for z in (0, 1)
    }
    return (GraphSpec("A_complement_C10", 5, 5, tuple(sorted(universe - c10))),
            GraphSpec("B_complement_C4_C6", 5, 5, tuple(sorted(universe - c4_c6))))


def normalized_spectrum(g):
    a = nx.to_numpy_array(g, weight=None)
    d = a.sum(axis=1)
    # Active alphabets exclude isolated nodes. Do not silently regularize them.
    if np.any(d == 0):
        raise ValueError("Isolated vertex in active alphabet")
    values = np.linalg.eigvalsh(np.eye(len(g)) - a / np.sqrt(d[:, None] * d[None, :]))
    return [0.0 if abs(x) < 1e-12 else float(x) for x in values]


def all_cycle_lengths(g):
    """Every undirected simple cycle once: minimal start and one orientation."""
    nodes = list(g)
    adjacency = [sorted(nodes.index(v) for v in g[u]) for u in nodes]
    counts = Counter()

    def visit(start, path):
        for v in adjacency[path[-1]]:
            if v == start:
                if len(path) >= 3 and path[1] < path[-1]:
                    counts[len(path)] += 1
            elif v > start and v not in path:
                visit(start, path + [v])

    for start in range(len(nodes)):
        visit(start, [start])
    return dict(sorted(counts.items()))


def graph_metrics(spec):
    g = graph(spec)
    spectrum = normalized_spectrum(g)
    a = nx.to_numpy_array(g, weight=None)
    combinatorial = np.linalg.eigvalsh(np.diag(a.sum(1)) - a)
    distances, cross = Counter(), Counter()
    all_dist = dict(nx.all_pairs_shortest_path_length(g))
    for u, v in combinations(g, 2):
        distance = all_dist[u].get(v, "unreachable")
        distances[str(distance)] += 1
        if u[0] != v[0]:
            cross[str(distance)] += 1
    # Independent exact C4 formula from pairs of key neighborhoods.
    c4 = sum(len(set(g[("k", i)]) & set(g[("k", j)])) *
             (len(set(g[("k", i)]) & set(g[("k", j)])) - 1) // 2
             for i, j in combinations(range(spec.nk), 2))
    cycles = all_cycle_lengths(g)
    if cycles.get(4, 0) != c4:
        raise AssertionError("Independent 4-cycle count disagrees")
    twins = {part: [[i, j] for i, j in combinations(range(n), 2)
                    if set(g[(part, i)]) == set(g[(part, j)])]
             for part, n in (("k", spec.nk), ("v", spec.nv))}
    return {"spec": asdict(spec), "degrees_K": [g.degree(("k", i)) for i in range(spec.nk)],
            "degrees_V": [g.degree(("v", i)) for i in range(spec.nv)],
            "connected": nx.is_connected(g), "components": [sorted(c) for c in nx.connected_components(g)],
            "normalized_laplacian_spectrum": spectrum, "lambda2_normalized": spectrum[1],
            "algebraic_connectivity_combinatorial": float(max(0, combinatorial[1])),
            "all_simple_cycles_by_length": cycles, "cycle_space_dimension": len(spec.edges) - len(g) + nx.number_connected_components(g),
            "distance_histogram_unordered": dict(sorted(distances.items())),
            "cross_part_distance_histogram": dict(sorted(cross.items())),
            "diameter": nx.diameter(g) if nx.is_connected(g) else None, "same_part_twins": twins}


def _degree_sorted(spec):
    g = graph(spec)
    ks = sorted(range(spec.nk), key=lambda x: (g.degree(("k", x)), x))
    vs = sorted(range(spec.nv), key=lambda x: (g.degree(("v", x)), x))
    kp, vp = {v: i for i, v in enumerate(ks)}, {v: i for i, v in enumerate(vs)}
    return GraphSpec(spec.name, spec.nk, spec.nv, tuple(sorted((kp[k], vp[v]) for k, v in spec.edges)))


def find_small_pair(nk, nv, connected):
    """Bounded exhaustive labeled-matrix search, exact VF2 after degree sorting."""
    if nk * nv > 16:
        raise ValueError("Exhaustive search capped at 16 possible edges")
    representatives = defaultdict(list)
    examined = 0
    for mask in range(1 << (nk * nv)):
        examined += 1
        edges = tuple((i, j) for i in range(nk) for j in range(nv) if mask & (1 << (i * nv + j)))
        raw = GraphSpec(f"mask_{mask}", nk, nv, edges)
        g = graph(raw)
        if any(d == 0 for _, d in g.degree()) or (connected and not nx.is_connected(g)):
            continue
        spec = _degree_sorted(raw)
        h = graph(spec)
        signature = (tuple(h.degree(("k", i)) for i in range(nk)),
                     tuple(h.degree(("v", i)) for i in range(nv)))
        duplicate = False
        for previous in representatives[signature]:
            if isomorphic(spec, previous):
                duplicate = True
                break
            if not np.allclose(normalized_spectrum(h), normalized_spectrum(graph(previous)), atol=1e-10, rtol=0):
                return {"examined_masks": examined, "complete_search": False,
                        "pair": [graph_metrics(previous), graph_metrics(spec)]}
        if not duplicate:
            representatives[signature].append(spec)
    return {"examined_masks": examined, "complete_search": True, "pair": None}


def minimum_catalog():
    return {"balanced_3_disconnected_allowed": find_small_pair(3, 3, False),
            "balanced_3_connected": find_small_pair(3, 3, True),
            "unbalanced_3_4_connected": find_small_pair(3, 4, True),
            "balanced_4_connected": find_small_pair(4, 4, True),
            "regular_connected_minimum_balanced": 5,
            "regular_minimum_proof": "For n<=4: d=1 connected only at n=1; d=n complete; d=2 connected is C_2n; n=4,d=3 is K4,4 minus perfect matching. Each is unique. For unequal partitions of size<=2, column degrees plus row degrees determine the graph up to within-part permutations. No isolated active symbols."}


def _encode(writes, query_keys, layout_schema, seed, namespace, **metadata):
    positions, query_positions = layout_schema
    if len(writes) != len(positions) or len(query_keys) != len(query_positions):
        raise ValueError("Wrong layout")
    tokens = rng(seed, namespace).choices(range(NOISE0, 275), k=LENGTH)
    memory = {}
    for position, (k, v) in zip(positions, writes):
        if not (0 <= k < 5 and 0 <= v < 5) or position + 2 >= min(query_positions):
            raise ValueError("Invalid write or noncausal layout")
        tokens[position:position + 3] = [1, KEY0 + k, VALUE0 + v]
        memory[k] = v
    queries = []
    for position, k in zip(query_positions, query_keys):
        tokens[position:position + 2] = [2, KEY0 + k]
        queries.append({"position": position + 1, "key": KEY0 + k, "target": VALUE0 + memory[k]})
    return {"tokens": tokens, "queries": queries, "sha256": digest(tokens),
            "namespace": namespace, "associations": len(set(k for k, _ in writes)), **metadata}


def oracle(example):
    """Independent grammar parser; answer found by reverse history scan, not encoder memory."""
    tokens, history, queries, i = example["tokens"], [], [], 0
    while i < len(tokens):
        token = tokens[i]
        if token == 1:
            if i + 2 >= len(tokens) or not KEY0 <= tokens[i + 1] < KEY0 + 5 or not VALUE0 <= tokens[i + 2] < VALUE0 + 5:
                raise AssertionError("Malformed WRITE")
            history.append((tokens[i + 1], tokens[i + 2], i + 2))
            i += 3
        elif token == 2:
            if i + 1 >= len(tokens) or not KEY0 <= tokens[i + 1] < KEY0 + 5:
                raise AssertionError("Malformed QUERY")
            k = tokens[i + 1]
            previous = [(v, p) for key, v, p in history if key == k]
            if not previous:
                raise AssertionError("Query precedes binding")
            queries.append({"position": i + 1, "key": k, "target": previous[-1][0]})
            i += 2
        elif NOISE0 <= token < 275:
            i += 1
        else:
            raise AssertionError("Unexpected token outside grammar")
    if len(tokens) != LENGTH or queries != example["queries"] or digest(tokens) != example["sha256"]:
        raise AssertionError("Length, supervision or content hash mismatch")
    if len({k for k, _, _ in history}) != example["associations"]:
        raise AssertionError("Association count disagrees with serialized grammar")
    return history, queries


def training_data(spec, split, seed=31003, cycles=1):
    if split not in ("train", "validation") or cycles < 1 or (spec.nk, spec.nv) != (5, 5):
        raise ValueError("Invalid training namespace/dimensions")
    if any(degree != 3 for _, degree in graph(spec).degree()):
        raise ValueError("Balanced stream requires the chosen 3-regular family")
    data = []
    pairs = [(a, b) for a in sorted(spec.edges) for b in sorted(spec.edges) if a[0] != b[0]]
    for cycle in range(cycles):
        cycle_start = len(data)
        for layout_id, layout in enumerate(LAYOUTS):
            for a, b in pairs:
                for query_order in (0, 1):
                    query_keys = [a[0], b[0]][::1 if query_order == 0 else -1]
                    namespace = f"{split}:{cycle}:{len(data)}"
                    data.append(_encode([a, b], query_keys, layout, seed, namespace,
                                        split=split, layout=layout_id, cycle=cycle))
        # Shared index permutation per complete balanced cycle. Token names never change.
        block = data[cycle_start:]
        rng(seed, f"{split}:order:{cycle}").shuffle(block)
        data[cycle_start:] = block
    return data


def common_support(a, b):
    universe = set(product(range(5), repeat=2))
    return set(a.edges) & set(b.edges), universe - set(a.edges) - set(b.edges)


def common_matchings(common_seen):
    matches = [p for p in permutations(range(5)) if all((k, p[k]) in common_seen for k in range(5))]
    return next((a, b) for a in matches for b in matches if all(a[k] != b[k] for k in range(5)))


def evaluation_data(a, b, seed=33003):
    """All suites are shared byte-for-byte across arms. Never use them for tuning."""
    common_seen, common_held = common_support(a, b)
    if not {(i, i) for i in range(5)} <= common_held:
        raise ValueError("Generate canonical suites before whole-replicate relabeling")
    out = {name: [] for name in ("lookup", "unseen_counterfactual", "overwrite_seen", "overwrite_unseen")}
    for layout_id, layout in enumerate(LAYOUTS):
        for k, j in permutations(range(5), 2):
            for v, w in product(range(5), repeat=2):
                for qkeys in ([k, j], [j, k]):
                    i = len(out["lookup"])
                    out["lookup"].append(_encode([(k, v), (j, w)], qkeys, layout, seed, f"lookup:{i}",
                                                  split="test", layout=layout_id))
    first, second = common_matchings(common_seen)
    pair_index = 0
    for k in range(5):
        held_values = sorted(v for key, v in common_held if key == k)
        for low, high in combinations(held_values, 2):
            for j in range(5):
                if j == k:
                    continue
                for layout_id, layout in enumerate(LAYOUTS):
                    for reverse_writes, reverse_query in product((False, True), repeat=2):
                        pair_id = f"commonheld:{pair_index}"
                        for value in (low, high):
                            writes = [(k, value), (j, first[j])][::(-1 if reverse_writes else 1)]
                            qkeys = [k, j][::(-1 if reverse_query else 1)]
                            out["unseen_counterfactual"].append(_encode(writes, qkeys, layout, seed, pair_id,
                                split="test", pair_id=pair_id, focus_key=KEY0 + k, layout=layout_id))
                        pair_index += 1
    for tag, final in (("overwrite_seen", second), ("overwrite_unseen", tuple(range(5)))):
        for k, j in permutations(range(5), 2):
            for layout_id, layout in enumerate(OVERWRITE_LAYOUTS):
                for reverse_writes, reverse_query in product((False, True), repeat=2):
                    writes = [(k, first[k]), (j, first[j])][::(-1 if reverse_writes else 1)] + [(k, final[k])]
                    qkeys = [k, j][::(-1 if reverse_query else 1)]
                    i = len(out[tag])
                    out[tag].append(_encode(writes, qkeys, layout, seed, f"{tag}:{i}", split="test",
                                            focus_key=KEY0 + k, layout=layout_id))
    return out


def frequency_signature(data):
    counts = Counter()
    for ex in data:
        history, queries = oracle(ex)
        counts["examples"] += 1
        counts["tokens"] += len(ex["tokens"])
        counts["writes"] += len(history)
        counts[f"associations:{ex['associations']}"] += 1
        for key, value, _ in history:
            counts[f"write_key:{key}"] += 1
            counts[f"write_value:{value}"] += 1
        for position, token in enumerate(ex["tokens"]):
            counts[f"position:{position}:token:{token}"] += 1
        for q in queries:
            counts["queries"] += 1
            counts[f"label:{q['target']}"] += 1
            counts[f"querykey:{q['key']}"] += 1
            counts[f"supervised_position:{q['position']}"] += 1
            last_write = next(p for k, _, p in reversed(history) if k == q["key"])
            counts[f"fact_query_distance:{q['position'] - last_write}"] += 1
    return dict(sorted(counts.items()))


def assert_matched_frequencies(left, right):
    a, b = frequency_signature(left), frequency_signature(right)
    if a != b:
        raise AssertionError("Token/position/label/query frequency mismatch")
    return a


def assert_no_leakage(train, validation, suites):
    hashes = lambda data: {ex["sha256"] for ex in data}
    train_hash, validation_hash = hashes(train), hashes(validation)
    if len(train_hash) != len(train) or len(validation_hash) != len(validation):
        raise AssertionError("Duplicate raw training/validation input")
    if train_hash & validation_hash:
        raise AssertionError("Train/validation exact-content leakage")
    for data in suites.values():
        for ex in data:
            oracle(ex)
        if (train_hash | validation_hash) & hashes(data):
            raise AssertionError("Train/test or validation/test exact-content leakage")


def assert_training_support(spec, train):
    allowed = set(spec.edges)
    exposure = Counter()
    for ex in train:
        history, _ = oracle(ex)
        if len(history) != 2 or len({k for k, _, _ in history}) != 2:
            raise AssertionError("Training association/write contract changed")
        for k, v, _ in history:
            edge = k - KEY0, v - VALUE0
            if edge not in allowed:
                raise AssertionError("Held-out binding entered training")
            exposure[edge] += 1
    if set(exposure) != allowed or len(set(exposure.values())) != 1:
        raise AssertionError("Unequal edge exposure")
    return {f"{k},{v}": exposure[k, v] for k, v in sorted(exposure)}


def unseen_cells(data, common_seen, common_held):
    cells = []
    for i, ex in enumerate(data):
        history, queries = oracle(ex)
        bindings = {k - KEY0: v - VALUE0 for k, v, _ in history}
        for q in queries:
            k, v = q["key"] - KEY0, q["target"] - VALUE0
            if (k, v) in common_held and all((key, val) in common_seen for key, val in bindings.items() if key != k):
                cells.append((i, q["position"], k, v))
    if not cells or { (k, v) for _, _, k, v in cells } != common_held:
        raise AssertionError("Common-unseen stratum unavailable")
    return cells


def relabel_spec(spec, kp, vp):
    if sorted(kp) != list(range(spec.nk)) or sorted(vp) != list(range(spec.nv)):
        raise ValueError("Not a within-part permutation")
    return GraphSpec(spec.name, spec.nk, spec.nv, tuple(sorted((kp[k], vp[v]) for k, v in spec.edges)))


def relabel_examples(data, kp, vp):
    mapping = {KEY0 + i: KEY0 + kp[i] for i in range(5)} | {VALUE0 + i: VALUE0 + vp[i] for i in range(5)}
    result = []
    for ex in data:
        item = {**ex, "tokens": [mapping.get(t, t) for t in ex["tokens"]],
                "queries": [{**q, "key": mapping[q["key"]], "target": mapping[q["target"]]} for q in ex["queries"]]}
        if "focus_key" in ex:
            item["focus_key"] = mapping[ex["focus_key"]]
        item["sha256"] = digest(item["tokens"])
        oracle(item)
        result.append(item)
    return result


def planned_budget(examples_per_cycle=720, cycles=20, batch_size=16):
    examples = examples_per_cycle * cycles
    if cycles < 1 or batch_size < 1 or examples % batch_size or examples_per_cycle != 720:
        raise ValueError("Incomplete balanced cycles/batches")
    return {"cycles": cycles, "examples": examples, "sequence_length": LENGTH,
            "train_tokens": examples * LENGTH, "supervised_queries": examples * 2,
            "batch_size": batch_size, "optimizer_steps": examples // batch_size,
            "architecture": {"kind": "unchanged_Transformer", "layers": 2, "width": 192, "heads": 4,
                             "ffn_hidden": 608, "vocabulary": 275, "parameters": 1101888},
            "early_stopping": False, "wall_time_equality": "not measured or guaranteed"}


def assert_equal_budget(a, b):
    if a != b or any(item != planned_budget(cycles=item["cycles"], batch_size=item["batch_size"]) for item in (a, b)):
        raise AssertionError("Planned shape/token/query/step budget mismatch")


def _corpus_digest(data):
    return digest([{ "tokens": ex["tokens"], "queries": ex["queries"] } for ex in data])


def audit_design(seed=31003, cycles=1, rename_seeds=tuple(range(1101, 1111))):
    a, b = constructions()
    if isomorphic(a, b) or isomorphic(a, b, False):
        raise AssertionError("Graphs are isomorphic")
    metrics = [graph_metrics(s) for s in (a, b)]
    for key in ("degrees_K", "degrees_V", "distance_histogram_unordered", "cross_part_distance_histogram"):
        if metrics[0][key] != metrics[1][key]:
            raise AssertionError(f"Structural control mismatch: {key}")
    if np.allclose(metrics[0]["normalized_laplacian_spectrum"], metrics[1]["normalized_laplacian_spectrum"], atol=1e-10, rtol=0):
        raise AssertionError("No spectral contrast")
    train = [training_data(s, "train", seed, cycles) for s in (a, b)]
    validation = [training_data(s, "validation", seed, cycles) for s in (a, b)]
    frequency = assert_matched_frequencies(*train)
    assert_matched_frequencies(*validation)
    suites = evaluation_data(a, b, seed)
    # One canonical suite object is deliberately shared; no arm-specific test DGP.
    for s, t, v in zip((a, b), train, validation):
        assert_training_support(s, t)
        assert_training_support(s, v)
        assert_no_leakage(t, v, suites)
    common_seen, common_held = common_support(a, b)
    cells = unseen_cells(suites["lookup"], common_seen, common_held)
    rename_checks = []
    for rename_seed in rename_seeds:
        p, q = list(range(5)), list(range(5))
        randomizer = rng(rename_seed, "WHOLE_REPLICATE_RELABELING")
        randomizer.shuffle(p); randomizer.shuffle(q)
        specs = [relabel_spec(s, p, q) for s in (a, b)]
        transformed_train = [relabel_examples(t, p, q) for t in train]
        transformed_val = [relabel_examples(v, p, q) for v in validation]
        transformed_suites = {name: relabel_examples(data, p, q) for name, data in suites.items()}
        assert_matched_frequencies(*transformed_train)
        for old, new, t, v in zip((a, b), specs, transformed_train, transformed_val):
            if not isomorphic(old, new):
                raise AssertionError("Relabeling changed topology")
            if not np.allclose(normalized_spectrum(graph(old)), normalized_spectrum(graph(new)), atol=1e-10, rtol=0):
                raise AssertionError("Relabeling changed spectrum")
            assert_training_support(new, t)
            assert_no_leakage(t, v, transformed_suites)
        if isomorphic(*specs):
            raise AssertionError("Relabeling collapsed contrast")
        cs, ch = common_support(*specs)
        if len(unseen_cells(transformed_suites["lookup"], cs, ch)) != len(cells):
            raise AssertionError("Relabeling changed unseen availability")
        rename_checks.append({"seed": rename_seed, "keys": p, "values": q, "status": "PASS"})
    pair_groups = defaultdict(list)
    for ex in suites["unseen_counterfactual"]:
        pair_groups[ex["pair_id"]].append(ex)
    for pair in pair_groups.values():
        x, y = pair
        if sum(a != b for a, b in zip(x["tokens"], y["tokens"])) != 1:
            raise AssertionError("Counterfactual changes more than one value token")
        key = x["focus_key"]
        targets = [next(q["target"] for q in ex["queries"] if q["key"] == key) for ex in pair]
        if targets[0] == targets[1]:
            raise AssertionError("Counterfactual answer did not change")
    budgets = [planned_budget(examples_per_cycle=len(t) // cycles) for t in train]
    assert_equal_budget(*budgets)
    budget = budgets[0]
    return {"decision": "GO_DESIGN_ONLY", "graphs": metrics, "part_preserving_isomorphic": False,
            "uncolored_isomorphic": False, "common_seen_edges": sorted(common_seen),
            "common_held_edges": sorted(common_held), "frequency_signature": frequency,
            "train_edge_exposures": [assert_training_support(s, t) for s, t in zip((a, b), train)],
            "fixture_counts": {"train_per_arm": len(train[0]), "validation_per_arm": len(validation[0]),
                               **{name: len(data) for name, data in suites.items()}},
            "common_unseen_query_cells": len(cells), "same_query_counterfactual_pairs": len(pair_groups),
            "eligible_counterfactual_keys": sorted({ex["focus_key"] - KEY0 for ex in suites["unseen_counterfactual"]}),
            "base_labeled_queries_oracle_checked": sum(2 * len(t) for t in train + validation) + sum(2 * len(t) for t in suites.values()),
            "fixture_sha256": {"train": [_corpus_digest(t) for t in train],
                               "validation": [_corpus_digest(v) for v in validation],
                               **{name: _corpus_digest(data) for name, data in suites.items()}},
            "relabelings": rename_checks, "planned_budget_per_arm": budget,
            "baseline_limits": {"marginal_random_expected": .2, "uniform_training_support_complement_expected_on_unseen": .5,
                                "deterministic_context_blind_both_correct_on_value_counterfactual_pairs": 0.0},
            "limitations": ["Joint edge frequencies intentionally differ: their support is the intervention.",
                            "Cycles, twins and singular values co-vary; lambda2 is not isolated.",
                            "Counterfactual common-held values available for only 3 of 5 abstract keys.",
                            "Fixtures exposed; no sealed final test, neural training or wall-time claim."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=31003)
    parser.add_argument("--cycles", type=int, default=1)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Immutable output directory already exists")
    started = time.perf_counter()
    start_time = datetime.now(timezone.utc).isoformat()
    result = audit_design(args.seed, args.cycles)
    result["minimum_catalog"] = minimum_catalog()
    elapsed = time.perf_counter() - started
    sources = [Path(__file__), Path(__file__).with_name("PROTOCOL_DRAFT.md"),
               Path(__file__).with_name("PROTECTED.json"),
               Path(__file__).parent / "tests/test_graph_design.py", ROOT / "pyproject.toml"]
    frozen = json.loads(Path(__file__).with_name("PROTECTED.json").read_text())["sha256"]
    preservation = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h for p, h in frozen.items()}
    if not all(preservation.values()):
        raise AssertionError("Frozen EXP-001/002 changed")
    metadata = {"experiment_id": "EXP-003-Q1-DESIGN", "fixture_only": True,
                "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
                "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                "environment": {"python": sys.version, "os": platform.platform(),
                                "cpu": next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")), platform.processor()),
                                "ram_bytes": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
                                "threads": {key: os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
                                "networkx": nx.__version__, "numpy": np.__version__, "neural_training": False},
                "execution": {"command_line": sys.argv, "seed": args.seed, "cycles": args.cycles, "wall_seconds": elapsed,
                              "measured_interval": "audit_design + minimum_catalog, excluding process startup, preservation and output I/O",
                              "start_time_utc": start_time, "end_time_utc": datetime.now(timezone.utc).isoformat(),
                              "relabel_seeds": list(range(1101, 1111)), "parent_timeout_seconds": 120},
                "preservation": {"protected_files_checked": len(preservation), "status": "PASS"},
                "artifact_kind": "exposed procedural design fixtures; no final holdout or learned result"}
    args.output.mkdir(parents=True)
    (args.output / "design.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (args.output / "README.md").write_text("# EXP-003 Q1 design fixture\n\nNo neural training.\n\n```bash\n.venv/bin/python experiments/EXP-003/graph_design.py --output /tmp/exp003-design-replay\n```\n\nUse a fresh output directory. Compare design.json (exact integers/hashes; spectra tolerance1e-10). Metadata elapsed time and paths may differ. This is not a sealed test.\n")
    print(json.dumps({"decision": result["decision"], "wall_seconds": elapsed, "output": str(args.output)}))


if __name__ == "__main__":
    main()
