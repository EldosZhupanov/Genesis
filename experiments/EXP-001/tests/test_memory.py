import copy
from dataclasses import asdict
import json
from pathlib import Path

import pytest
import torch
from genesis.data_mqar import MQARConfig, minimum_length, sample, targets
from genesis.delta_memory import delta_update
from genesis.experiment_metrics import audit_example, oracle, summarize
from genesis.memory_models import Cache, FAMILIES, MemoryLM, ModelConfig, cache_bytes, matched_configs

torch.set_num_threads(2)


@pytest.mark.parametrize("family", FAMILIES)
def test_full_chunked_token_causality_gradient(family):
    torch.manual_seed(42)
    cfg = ModelConfig(family, vocab_size=64, width=16, layers=2, heads=4, ffn_hidden=32, window=4)
    model = MemoryLM(cfg).eval()
    x = torch.randint(0, 64, (2, 13))
    with torch.no_grad():
        full, full_cache, _ = model(x)
        state, chunks = None, []
        for a, b in ((0, 3), (3, 8), (8, 13)):
            logits, state, _ = model(x[:, a:b], state)
            chunks.append(logits)
        torch.testing.assert_close(full, torch.cat(chunks, 1), atol=3e-5, rtol=3e-5)
        state, outputs = None, []
        for i in range(x.shape[1]):
            logits, state, _ = model(x[:, i:i + 1], state)
            outputs.append(logits)
        torch.testing.assert_close(full, torch.cat(outputs, 1), atol=3e-5, rtol=3e-5)
        other = x.clone(); other[:, 7:] = (other[:, 7:] + 7) % 64
        torch.testing.assert_close(full[:, :7], model(other)[0][:, :7], atol=3e-5, rtol=3e-5)
        one = model(x[:1])[0]
        torch.testing.assert_close(full[:1], one, atol=3e-5, rtol=3e-5)
        assert full_cache.position == 13
        if family in ("hybrid", "delta", "gated_delta"):
            _, later, _ = model(torch.randint(0, 64, (2, 5)), full_cache)
            assert cache_bytes(later) == cache_bytes(full_cache)
    model.train()
    loss = model(x)[0].square().mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_delta_dense_formula_and_selective_overwrite():
    state = torch.zeros(1, 1, 2, 3, dtype=torch.float64)
    k1 = torch.tensor([[[1., 0, 0]]], dtype=torch.float64)
    k2 = torch.tensor([[[0., 1, 0]]], dtype=torch.float64)
    v1 = torch.tensor([[[2., -3.]]], dtype=torch.float64)
    v2 = torch.tensor([[[4., 5.]]], dtype=torch.float64)
    one = torch.ones(1, 1, dtype=torch.float64)
    state = delta_update(delta_update(state, k1, v1, one), k2, v2, one)
    replacement = v1 + 7
    state = delta_update(state, k1, replacement, one)
    torch.testing.assert_close(state @ k1.unsqueeze(-1), replacement.unsqueeze(-1))
    torch.testing.assert_close(state @ k2.unsqueeze(-1), v2.unsqueeze(-1))
    alpha, beta = one * .5, one * .75
    gated = delta_update(state, k1, v1, beta, alpha)
    expected = alpha[..., None, None] * (state @ (torch.eye(3) - beta[..., None, None] * k1[..., :, None] * k1[..., None, :])) + beta[..., None, None] * v1[..., :, None] * k1[..., None, :]
    torch.testing.assert_close(gated, expected)
    torch.testing.assert_close(gated @ k2.unsqueeze(-1), .5 * v2.unsqueeze(-1))


@pytest.mark.parametrize("family", ("delta", "gated_delta", "hybrid"))
def test_long_reference_is_finite(family):
    torch.manual_seed(3)
    model = MemoryLM(ModelConfig(family, width=16, ffn_hidden=32, layers=1)).eval()
    with torch.no_grad():
        logits, _, _ = model(torch.randint(0, 275, (1, 512)))
    assert torch.isfinite(logits).all()


def test_mqar_multiple_queries_oracle_overwrite_and_no_answers():
    cfg = MQARConfig()
    ex = sample(cfg, 128, 8, "overwrite", 123, "train", 0)
    checked = audit_example(ex, asdict(cfg))
    assert len(checked) == 4 and sum(q["overwritten"] for q in checked) == 1
    assert len({q["key"] for q in checked}) == 4
    labels = targets(ex)
    assert sum(v != -100 for v in labels) == 4
    assert ex["tokens"][-8::2] == [2] * 4
    assert all(3 <= t < cfg.value_start for t in ex["tokens"][-7::2])
    for q in checked:
        assert oracle(ex["tokens"][:q["position"] + 1])[-1]["target"] == q["target"]
    delay = sample(cfg, 1024, 8, "delay", 123, "test", 0)
    assert min(q["distance"] for q in delay["queries"]) > 900
    corrupt = copy.deepcopy(ex); corrupt["queries"][0]["target"] += 1
    with pytest.raises(ValueError, match="mismatch"):
        audit_example(corrupt, asdict(cfg))


def test_data_reproducibility_splits_infeasible_and_exact_metrics():
    cfg = MQARConfig()
    samples = [sample(cfg, 128, 8, "delay", 11, split, 0) for split in ("train", "validation", "test")]
    assert len({s["sha256"] for s in samples}) == 3
    assert samples[0] == sample(cfg, 128, 8, "delay", 11, "train", 0)
    with pytest.raises(ValueError, match="INFEASIBLE"):
        sample(cfg, 128, 64, "overwrite", 11, "train", 0)
    rows = [{"example": e, "predictions": [q["target"] for q in e["queries"]]} for e in samples]
    stats = summarize(rows, asdict(cfg))
    assert stats["groups"]["all"] == {"correct": 12, "total": 12, "accuracy": 1.0}


def test_matching_checkpoint_and_input_validation(tmp_path):
    configs, counts = matched_configs()
    assert all(1_000_000 <= n <= 5_000_000 and abs(n / 1_100_000 - 1) <= .05 for n in counts.values())
    assert max(counts.values()) / min(counts.values()) < 1.05
    torch.manual_seed(7)
    cfg = ModelConfig("transformer", width=16, layers=1, ffn_hidden=32)
    model = MemoryLM(cfg)
    x = torch.randint(0, 275, (1, 6))
    expected = model(x)[0]
    path = tmp_path / "checkpoint.pt"
    torch.save({"model": model.state_dict(), "config": asdict(cfg)}, path)
    saved = torch.load(path, weights_only=True)
    loaded = MemoryLM(ModelConfig(**saved["config"])); loaded.load_state_dict(saved["model"])
    torch.testing.assert_close(expected, loaded(x)[0], atol=0, rtol=0)
    with pytest.raises(ValueError):
        model(torch.empty(1, 0, dtype=torch.long))
    with pytest.raises(ValueError):
        MemoryLM(ModelConfig("unknown"))


@pytest.mark.parametrize("family", FAMILIES)
def test_cuda_smoke(family):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = MemoryLM(ModelConfig(family, width=16, layers=1, ffn_hidden=32)).cuda()
    x = torch.randint(0, 275, (1, 16), device="cuda")
    logits, cache, _ = model(x)
    logits.square().mean().backward()
    torch.cuda.synchronize()
    assert torch.isfinite(logits).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    with torch.no_grad():
        first, state, _ = model(x[:, :7])
        second, _, _ = model(x[:, 7:], state)
        torch.testing.assert_close(logits, torch.cat((first, second), 1), atol=5e-5, rtol=5e-5)


def test_runner_persistence_timeout_and_no_overwrite(tmp_path):
    from genesis.memory_experiment import run
    cfg = {"task": asdict(MQARConfig()), "target_parameters": 16000, "width": 16,
           "layers": 1, "heads": 4, "window": 4, "families": ["transformer"],
           "steps": 1, "batch_size": 1, "train_length": 64, "train_associations": [8],
           "seed": 42, "data_seed": 99, "validation_examples": 1,
           "eval_lengths": [64], "eval_associations": [8], "eval_examples_per_cell": 1,
           "lr": .001, "weight_decay": .01, "clip_grad_norm": 1., "validation_every": 1,
           "perf_lengths": [64], "perf_repeats": 1, "decode_tokens": 2,
           "lesion_lengths": [64], "wall_budget_seconds": 60}
    out = tmp_path / "smoke"
    result = run(cfg, out, torch.device("cpu"))
    assert result["all_complete"]
    assert (out / "transformer.pt").exists()
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("exp001_evaluate", Path(__file__).parents[1] / "evaluate.py")
    evaluator = module_from_spec(spec); spec.loader.exec_module(evaluator)
    assert evaluator.audit(out, "cpu")["audit"] == "PASS"
    with pytest.raises(FileExistsError):
        run(cfg, out, torch.device("cpu"))
    calibration = run(cfg, tmp_path / "calibration", torch.device("cpu"), calibration=True)
    assert calibration["all_complete"]
    assert calibration["records"]["transformer"]["eval_cost_probes"][0]["length"] == 64
    cfg["wall_budget_seconds"] = 0
    failed = run(cfg, tmp_path / "timeout", torch.device("cpu"))
    assert not failed["all_complete"]
    assert failed["records"]["transformer"]["status"] == "FAILED"
