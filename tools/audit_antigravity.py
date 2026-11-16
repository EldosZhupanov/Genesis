"""CPU-only counterexamples for the reviewed, pinned EXP001 draft; no training.

Run from the repository root. This executes ONLY the reviewed local snapshot,
whose digest is pinned below; it is not a sandbox for arbitrary Markdown code.
"""
import ast
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import sys
import types

import torch


def main():
    source = Path("results/antigravity_audit_001/experiment_001.input.txt")
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    expected = Path("results/antigravity_audit_001/source_hashes.json")
    manifest = json.loads(expected.read_text())
    if digest != manifest["experiment_001.md"]:
        raise ValueError("Snapshot changed: review before executing it")
    code, = re.findall(r"```python\n(.*?)```", raw.decode(), re.S)
    tree = ast.parse(code)
    module = types.ModuleType("reviewed_exp001")
    sys.modules[module.__name__] = module
    torch.set_num_threads(1)
    torch.manual_seed(101)
    exec(compile(tree, str(source), "exec"), module.__dict__)
    cfg = module.ExperimentConfig()
    with torch.no_grad():
        ffn = module.SwiGLUFFN(128, 192)
        ffn.ages.fill_(100)
        ffn.last_hidden_abs_mean = torch.ones(192)
        default_resets = module.apply_continual_plasticity_step(ffn)

        # Force one replacement to expose the separate indexing/output bugs.
        tiny = module.SwiGLUFFN(4, 8)
        for parameter in tiny.parameters():
            parameter.fill_(1)
        tiny.ages.fill_(100)
        x = torch.ones(1, 2, 4)
        before_output = tiny(x).clone()
        before_gate = tiny.w_gate.weight.clone()
        before_up = tiny.w_up.weight.clone()
        forced_resets = module.apply_continual_plasticity_step(
            tiny, replace_rate=1 / 8
        )
        output_change = float((tiny(x) - before_output).abs().max())
        incoming_unchanged = bool(
            torch.equal(before_gate, tiny.w_gate.weight)
            and torch.equal(before_up, tiny.w_up.weight)
        )

    count = module.compute_inference_state_bytes_per_layer
    full = count("Transformer-Baseline", 1024, cfg)
    reported = count("SG-GDN-Hybrid", 1024, cfg)
    corrected = reported + cfg.n_heads * cfg.d_head**2 * 2 + cfg.n_heads * 2
    # Exact scalar arithmetic for S=k=1, v=0, alpha=beta=1/2, mu=0.
    implemented_update = 0.5 * 1 + 0.5 * (0 - 1) * 1
    gated_delta_update = 0.5 * 1 * (1 - 0.5 * 1) + 0.5 * 0
    def gate(error):
        relative = math.tanh((error - 1) / (1 + 1e-5))
        return 1 / (1 + math.exp(-(1.5 * relative - 1)))

    classes = [node.name for node in tree.body if isinstance(node, ast.ClassDef)]
    expected_models = ["TransformerBaseline", "GRUBaseline", "SSMBaseline", "SGGDNHybrid"]
    result = {
        "source_sha256": digest,
        "python": platform.python_version(), "torch": str(torch.__version__),
        "device": "cpu", "threads": 1, "seed": 101,
        "training_steps": 0,
        "classes_defined": classes,
        "missing_full_models": [name for name in expected_models if name not in classes],
        "cbp_default_mature_192_resets": default_resets,
        "cbp_forced_resets": forced_resets,
        "cbp_forced_incoming_weights_unchanged": incoming_unchanged,
        "cbp_forced_max_output_jump": output_change,
        "hypothetical_stream_state_bf16_batch1_per_layer": {
            "transformer_bytes": full, "reported_hybrid_bytes": reported,
            "including_momentum_and_error_bytes": corrected,
            "reported_ratio": full / reported, "corrected_ratio": full / corrected,
            "excludes_parameters_activations_workspace": True,
            "streaming_api_implemented": False,
        },
        "scalar_recurrence_counterexample": {
            "implemented": implemented_update, "gated_delta": gated_delta_update,
        },
        "gate_counterexample_base0_running_error1": {
            "predictable_error0": gate(0), "unpredictable_error100": gate(100),
            "meaning": "Prediction error alone does not establish task relevance",
        },
    }
    assert len(result["missing_full_models"]) == 4
    assert default_resets == 0 and forced_resets == 1
    assert incoming_unchanged and output_change > 0
    assert implemented_update != gated_delta_update
    assert corrected == 32776
    result["counterexample_checks"] = "PASS"
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
