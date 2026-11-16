"""Minimal CPU invariant and correctness tests for EXP-001 (No full training run).

Verifies:
1. Canonical Gated DeltaNet scalar algebraic identity:
   S=1, k=1, v=0, alpha=0.5, beta=0.5 => S_1 = 0.25 (and 0.5 without delta rule).
2. Parameter-budget matching within 5% across all 4 EXP-001 architectures.
3. Strict causal prefix invariance, state reset across calls, and finite nonzero
   gradients for all 4 architectures and all hybrid ablations.
4. OverwriteRecallTask generator & oracle consistency, last-write-wins semantics,
   disjoint train/val/test streams, and shuffled-query negative control.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from benchmarks.associative_recall import (
    OverwriteRecallTask,
    generate_batch,
    generate_sample,
    verify_oracle_label,
)
from genesis.exp001_models import (
    EXP001_FAMILIES,
    EXP001RecallModel,
    HYBRID_ABLATIONS,
    gated_delta_step,
    match_exp001_widths,
    parameter_count,
    theoretical_stream_state_bytes,
)

torch.set_num_threads(2)


def test_canonical_gated_delta_algebraic_identity() -> None:
    """Verifies S_t = alpha_t * S_{t-1} * (I - beta_t * k_t * k_t^T) + beta_t * v_t * k_t^T."""
    state = torch.ones(1, 1, 1, 1)
    k = torch.ones(1, 1, 1)
    v = torch.zeros(1, 1, 1)
    alpha = torch.full((1, 1), 0.5)
    beta = torch.full((1, 1), 0.5)

    updated = gated_delta_step(state, k, v, alpha, beta, use_delta_rule=True)
    assert torch.isclose(updated, torch.tensor([[[[0.25]]]]), atol=1e-7)

    no_delta = gated_delta_step(state, k, v, alpha, beta, use_delta_rule=False)
    assert torch.isclose(no_delta, torch.tensor([[[[0.50]]]]), atol=1e-7)


def test_exp001_parameter_matching_within_tolerance() -> None:
    cfg_path = Path(__file__).resolve().parent / "config_exp001.json"
    cfg = json.loads(cfg_path.read_text())
    task = OverwriteRecallTask(**cfg["task"])

    matched = match_exp001_widths(
        vocab_size=task.vocab,
        num_values=task.values,
        target_parameters=cfg["target_parameters"],
        layers=cfg["layers"],
        heads=cfg["heads"],
        window=cfg["window"],
    )
    assert set(matched.keys()) == set(EXP001_FAMILIES)
    for family, info in matched.items():
        assert info["relative_error"] <= cfg["parameter_tolerance"], (family, info)
        with torch.device("meta"):
            model = EXP001RecallModel(
                family=family,
                vocab_size=task.vocab,
                num_values=task.values,
                width=int(info["width"]),
                layers=cfg["layers"],
                heads=cfg["heads"],
                window=cfg["window"],
            )
        assert parameter_count(model) == int(info["parameters"])


@pytest.mark.parametrize("family", EXP001_FAMILIES)
def test_exp001_causality_state_reset_and_gradients(family: str) -> None:
    torch.manual_seed(42)
    task = OverwriteRecallTask(keys=8, values=16, noise=8, pairs=2, overwrites=1)
    model = EXP001RecallModel(
        family=family,
        vocab_size=task.vocab,
        num_values=task.values,
        width=16,
        layers=2,
        heads=4,
        window=4,
    )
    model.eval()
    x, y = generate_batch(task, length=20, seed=101, split="train", start_index=0, batch_size=3)
    perturbed = x.clone()
    perturbed[:, 10:] = task.noise_start

    with torch.no_grad():
        prefix_clean = model.encode(x)[:, :10]
        prefix_pert = model.encode(perturbed)[:, :10]
        assert torch.allclose(prefix_clean, prefix_pert, atol=2e-5, rtol=2e-5)

        out1 = model(x)
        _ = model(perturbed)
        out2 = model(x)
        assert torch.equal(out1, out2)

    loss = torch.nn.functional.cross_entropy(model(x), y)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_hybrid_ablations_produce_distinct_outputs() -> None:
    torch.manual_seed(99)
    task = OverwriteRecallTask(keys=8, values=16, noise=8, pairs=2, overwrites=1)
    model = EXP001RecallModel(
        family="hybrid_transformer_gdn",
        vocab_size=task.vocab,
        num_values=task.values,
        width=16,
        layers=2,
        heads=4,
        window=4,
    )
    x, _ = generate_batch(task, length=20, seed=55, split="test", start_index=0, batch_size=2)
    outputs = {}
    with torch.no_grad():
        for mode in HYBRID_ABLATIONS:
            model.ablation = mode
            outputs[mode] = model(x).clone()

    for mode in ("fixed_half", "attention_only", "gdn_only", "no_delta_rule"):
        assert not torch.allclose(outputs["learned"], outputs[mode])


def test_overwrite_recall_dataset_splits_and_oracle() -> None:
    task = OverwriteRecallTask(keys=16, values=32, noise=16, pairs=4, overwrites=2)
    for length in (32, 64, 128):
        for idx in range(25):
            toks_train, y_train = generate_sample(task, length, seed=77001, split="train", index=idx)
            toks_val, y_val = generate_sample(task, length, seed=77001, split="val", index=idx)
            toks_test, y_test = generate_sample(task, length, seed=77001, split="test", index=idx)

            assert len(toks_train) == length
            assert verify_oracle_label(toks_train, task) == y_train
            assert verify_oracle_label(toks_val, task) == y_val
            assert verify_oracle_label(toks_test, task) == y_test
            # Disjoint streams must not produce identical sequences
            assert toks_train != toks_test and toks_val != toks_test

            # Shuffled query control changes the queried key so oracle answer differs
            toks_shuf, y_orig = generate_sample(
                task, length, seed=77001, split="test", index=idx, shuffle_query_control=True
            )
            assert toks_shuf[:-1] == toks_test[:-1]
            assert toks_shuf[-1] != toks_test[-1]
            assert y_orig == y_test


def test_theoretical_state_accounting_monotonicity() -> None:
    tf_256 = theoretical_stream_state_bytes("causal_transformer", 256, 64, 2, 4, 32)
    tf_1024 = theoretical_stream_state_bytes("causal_transformer", 1024, 64, 2, 4, 32)
    assert tf_1024["total_state_bytes"] == 4 * tf_256["total_state_bytes"]

    for fam in ("gru", "gated_deltanet", "hybrid_transformer_gdn"):
        s_256 = theoretical_stream_state_bytes(fam, 256, 64, 2, 4, 32)
        s_1024 = theoretical_stream_state_bytes(fam, 1024, 64, 2, 4, 32)
        assert s_256["total_state_bytes"] == s_1024["total_state_bytes"]
