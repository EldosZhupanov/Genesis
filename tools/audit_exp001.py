"""Small, CPU-only EXP-001 readiness witnesses. No optimizer or training run.

Run from repository root with .venv/bin/python tools/audit_exp001.py.
The test corpus below is exposed diagnostic data, never a future holdout.
"""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from benchmarks.associative_recall import (  # noqa: E402
    OverwriteRecallTask, generate_sample, verify_oracle_label,
)
from genesis.exp001_models import (  # noqa: E402
    EXP001RecallModel, HYBRID_ABLATIONS, gated_delta_step,
    match_exp001_widths, parameter_count,
)


def main() -> None:
    torch.set_num_threads(1)
    cfg = json.loads((ROOT / "experiments/EXP-001/config_exp001.json").read_text())
    task = OverwriteRecallTask(**cfg["task"])
    n = 1024
    overwritten = first_correct = oracle_correct = stale_matches = 0
    for index in range(n):
        tokens, label = generate_sample(task, 64, 77001, "test", index)
        first, last, counts = {}, {}, {}
        for i in range(3 * (task.pairs + task.overwrites)):
            if tokens[i] == 0:
                key, value = tokens[i + 1], tokens[i + 2] - task.value_start
                first.setdefault(key, value)
                last[key] = value
                counts[key] = counts.get(key, 0) + 1
        key = tokens[-1]
        overwritten += counts[key] > 1
        first_correct += first[key] == label
        oracle_correct += verify_oracle_label(tokens, task) == label
        shifted, old_label = generate_sample(task, 64, 77001, "test", index, True)
        assert shifted[:-1] == tokens[:-1] and shifted[-1] != key
        assert old_label == label
        stale_matches += verify_oracle_label(shifted, task) == old_label

    torch.manual_seed(101)
    # Independent float64 dense-matrix formula, not another call to the step.
    state = torch.randn(2, 3, 5, 4, dtype=torch.float64)
    k = torch.nn.functional.normalize(torch.randn(2, 3, 4, dtype=torch.float64), dim=-1)
    v = torch.randn(2, 3, 5, dtype=torch.float64)
    alpha, beta = torch.rand(2, 3, dtype=torch.float64), torch.rand(2, 3, dtype=torch.float64)
    factor = torch.eye(4) - beta[..., None, None] * k[..., :, None] * k[..., None, :]
    expected = alpha[..., None, None] * (state @ factor) + beta[..., None, None] * v[..., :, None] * k[..., None, :]
    actual = gated_delta_step(state, k, v, alpha, beta)
    error = float((actual - expected).abs().max())
    assert error < 1e-12

    matched = match_exp001_widths(task.vocab, task.values, cfg["target_parameters"])
    x = torch.tensor([generate_sample(task, 32, 77001, "val", 0)[0]])
    modes = {}
    for mode in HYBRID_ABLATIONS:
        torch.manual_seed(101)
        model = EXP001RecallModel(
            "hybrid_transformer_gdn", task.vocab, task.values,
            width=int(matched["hybrid_transformer_gdn"]["width"]), ablation=mode,
        )
        model(x).square().sum().backward()
        connected = sum(p.numel() for p in model.parameters() if p.grad is not None)
        modes[mode] = {"nominal_parameters": parameter_count(model),
                       "parameters_connected_to_loss": connected}
    assert modes["attention_only"]["parameters_connected_to_loss"] < modes["learned"]["parameters_connected_to_loss"]
    assert oracle_correct == n and stale_matches < n
    paths = ["src/genesis/exp001_models.py", "src/benchmarks/associative_recall.py",
             "experiments/EXP-001/config_exp001.json", "tools/audit_exp001.py"]
    result = {
        "audit_id": "audit_001", "training_steps": 0, "device": "cpu",
        "python": platform.python_version(), "torch": str(torch.__version__),
        "seed": 101, "diagnostic_corpus": {"seed": 77001, "split": "test", "length": 64,
            "examples": n, "status": "EXPOSED_DIAGNOSTIC_NOT_HOLDOUT",
            "query_targets_overwritten_key": overwritten,
            "first_write_predictions_correct": first_correct,
            "dictionary_oracle_correct": oracle_correct,
            "shuffled_query_old_label_matches_new_oracle": stale_matches},
        "gdn_dense_formula_max_abs_error_float64": error,
        "matched_main_models": matched, "hybrid_ablation_loss_connectivity": modes,
        "runner_status": "No EXP-001 training runner was supplied or exercised in this audit",
        "source_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths},
        "counterexample_checks": "PASS",
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
