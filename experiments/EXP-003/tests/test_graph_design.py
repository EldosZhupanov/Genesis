"""Graph/data invariants and adversarial failures; no neural optimization."""
import copy
import importlib.util
from pathlib import Path
import sys

import networkx as nx
import numpy as np
import pytest


PATH = Path(__file__).resolve().parents[1] / "graph_design.py"
SPEC = importlib.util.spec_from_file_location("exp003_graph_design", PATH)
g = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = g
SPEC.loader.exec_module(g)


@pytest.fixture(scope="module")
def data():
    a, b = g.constructions()
    return a, b, [g.training_data(s, "train") for s in (a, b)], g.evaluation_data(a, b)


def test_connected_nonisomorphic_regular_pair_and_exact_invariants():
    a, b = g.constructions()
    x, y = g.graph_metrics(a), g.graph_metrics(b)
    assert not g.isomorphic(a, b) and not g.isomorphic(a, b, False)
    assert x["connected"] and y["connected"]
    assert x["degrees_K"] == x["degrees_V"] == y["degrees_K"] == y["degrees_V"] == [3] * 5
    assert len(a.edges) == len(b.edges) == 15
    assert x["all_simple_cycles_by_length"][4] == 5
    assert y["all_simple_cycles_by_length"][4] == 6
    assert x["distance_histogram_unordered"] == y["distance_histogram_unordered"] == {"1": 15, "2": 20, "3": 10}
    assert x["cycle_space_dimension"] == y["cycle_space_dimension"] == 6
    assert x["lambda2_normalized"] == pytest.approx((5 - np.sqrt(5)) / 6)
    assert y["lambda2_normalized"] == pytest.approx(1 / 3)
    assert x["algebraic_connectivity_combinatorial"] == pytest.approx(3 * x["lambda2_normalized"])
    assert y["same_part_twins"] != x["same_part_twins"]


def test_isomorphism_catches_adjacency_changes_under_renaming():
    a, _ = g.constructions()
    renamed = g.relabel_spec(a, [4, 1, 3, 0, 2], [1, 0, 4, 3, 2])
    assert a.edges != renamed.edges
    assert g.isomorphic(a, renamed)
    np.testing.assert_allclose(g.normalized_spectrum(g.graph(a)), g.normalized_spectrum(g.graph(renamed)), atol=1e-10)
    with pytest.raises(ValueError):
        g.relabel_spec(a, [0] * 5, list(range(5)))


def test_cycle_enumerator_counts_all_lengths_not_cycle_basis_only():
    assert g.all_cycle_lengths(nx.cycle_graph(8)) == {8: 1}
    assert g.all_cycle_lengths(nx.complete_bipartite_graph(3, 3)) == {4: 9, 6: 6}


def test_small_alphabet_search_retains_disconnected_and_connected_findings():
    small = g.find_small_pair(3, 3, False)
    assert small["pair"] is not None
    connected = g.find_small_pair(3, 3, True)
    assert connected["pair"] is None and connected["complete_search"]
    assert connected["examined_masks"] == 512
    unequal = g.find_small_pair(3, 4, True)
    assert unequal["pair"] is not None
    assert all(x["connected"] for x in unequal["pair"])
    with pytest.raises(ValueError):
        g.find_small_pair(5, 5, True)


def test_exact_exposure_and_frequency_position_query_balance(data):
    a, b, train, _ = data
    frequency = g.assert_matched_frequencies(*train)
    assert len(train[0]) == len(train[1]) == 720
    assert frequency["tokens"] == 23040 and frequency["queries"] == 1440
    for s, t in zip((a, b), train):
        assert set(g.assert_training_support(s, t).values()) == {96}
    for token in range(131, 136):
        assert frequency[f"label:{token}"] == 288
    broken = [copy.deepcopy(train[0][0])] + train[0][1:]
    broken[0] = copy.deepcopy(train[0][1])
    with pytest.raises(AssertionError, match="frequency mismatch"):
        g.assert_matched_frequencies(train[0], broken)


def test_every_delivered_cycle_is_balanced_without_per_cycle_token_renaming():
    a, b = g.constructions()
    streams = [g.training_data(s, "train", cycles=2) for s in (a, b)]
    for start in (0, 720):
        g.assert_matched_frequencies(streams[0][start:start + 720], streams[1][start:start + 720])
        for spec, stream in zip((a, b), streams):
            assert set(g.assert_training_support(spec, stream[start:start + 720]).values()) == {96}
    assert not {ex['sha256'] for ex in streams[0][:720]} & {ex['sha256'] for ex in streams[0][720:]}


def test_support_leakage_oracle_and_shift_mutations_are_rejected(data):
    a, _, train, suites = data
    val = g.training_data(a, "validation")
    g.assert_no_leakage(train[0], val, suites)
    with pytest.raises(AssertionError, match="Train/test"):
        g.assert_no_leakage(train[0], val, {"bad": [train[0][0]]})
    leaked = g._encode([(0, 0), (1, 2)], [0, 1], g.LAYOUTS[0], 1, "bad")
    with pytest.raises(AssertionError, match="Held-out binding"):
        g.assert_training_support(a, [leaked])
    for field, value in (("target", 132), ("position", 0)):
        bad = copy.deepcopy(train[0][0])
        if field == "target":
            value = 131 + (bad["queries"][0]["target"] - 131 + 1) % 5
        bad["queries"][0][field] = value
        with pytest.raises(AssertionError, match="supervision"):
            g.oracle(bad)
    with pytest.raises(ValueError):
        g.training_data(a, "test")


def test_shared_heldout_strata_and_fixed_query_value_counterfactuals(data):
    a, b, _, suites = data
    seen, held = g.common_support(a, b)
    assert len(seen) == 13 and len(held) == 8
    assert len(suites["lookup"]) == 2000
    cells = g.unseen_cells(suites["lookup"], seen, held)
    assert len(cells) == 656
    assert {(k, v) for _, _, k, v in cells} == held
    pairs = {}
    for ex in suites["unseen_counterfactual"]:
        pairs.setdefault(ex["pair_id"], []).append(ex)
        g.oracle(ex)
    assert len(pairs) == 96
    assert {ex["focus_key"] - 3 for ex in suites["unseen_counterfactual"]} == {0, 2, 3}
    for x, y in pairs.values():
        assert sum(a != b for a, b in zip(x["tokens"], y["tokens"])) == 1
        focus = x["focus_key"]
        ax, ay = [next(q["target"] for q in ex["queries"] if q["key"] == focus) for ex in (x, y)]
        assert ax != ay
        assert (focus - 3, ax - 131) in held and (focus - 3, ay - 131) in held
        # Any fixed context-blind prediction cannot get both different answers.
        assert not any(p == ax and p == ay for p in range(131, 136))


def test_overwrite_seen_and_unseen_are_distinct_oracle_checked_diagnostics(data):
    a, b, _, suites = data
    seen, held = g.common_support(a, b)
    for tag, allowed in (("overwrite_seen", seen), ("overwrite_unseen", held)):
        assert len(suites[tag]) == 160
        for ex in suites[tag]:
            writes, queries = g.oracle(ex)
            focus = ex["focus_key"]
            versions = [(v, pos) for k, v, pos in writes if k == focus]
            assert len(versions) == 2 and versions[0][0] != versions[1][0]
            q = next(q for q in queries if q["key"] == focus)
            assert q["target"] == versions[-1][0]
            assert (focus - 3, q["target"] - 131) in allowed
            bad = copy.deepcopy(ex)
            next(q for q in bad["queries"] if q["key"] == focus)["target"] = versions[0][0]
            with pytest.raises(AssertionError):
                g.oracle(bad)


def test_consistent_whole_replicate_relabeling_preserves_all_data_contracts():
    report = g.audit_design(rename_seeds=(1101, 1102))
    assert report["decision"] == "GO_DESIGN_ONLY"
    assert len(report["relabelings"]) == 2
    assert all(x["status"] == "PASS" for x in report["relabelings"])


def test_renaming_only_labels_does_not_pass_oracle(data):
    _, _, train, _ = data
    bad = copy.deepcopy(train[0][0])
    bad["queries"][0]["target"] = 131 + (bad["queries"][0]["target"] - 131 + 1) % 5
    with pytest.raises(AssertionError):
        g.oracle(bad)


@pytest.mark.parametrize("field", ["optimizer_steps", "train_tokens", "batch_size"])
def test_planned_budget_equality_includes_steps_tokens_batches(field):
    a = g.planned_budget()
    assert a["examples"] == 14400 and a["train_tokens"] == 460800
    assert a["supervised_queries"] == 28800 and a["optimizer_steps"] == 900
    b = copy.deepcopy(a); b[field] += 1
    with pytest.raises(AssertionError, match="budget mismatch"):
        g.assert_equal_budget(a, b)
    with pytest.raises(ValueError):
        g.planned_budget(batch_size=17)


def test_planned_parameter_count_is_the_unchanged_model():
    from genesis.memory_models import MemoryLM, ModelConfig, parameter_count
    cfg = ModelConfig('transformer', width=192, layers=2, heads=4, ffn_hidden=608)
    assert parameter_count(MemoryLM(cfg)) == g.planned_budget()["architecture"]["parameters"]


def test_identical_but_internally_invalid_budgets_fail():
    budget = g.planned_budget()
    budget['architecture']['width'] = 128
    with pytest.raises(AssertionError, match='budget mismatch'):
        g.assert_equal_budget(budget, copy.deepcopy(budget))
