# Foundation engineering001 — Builder intake

Mode C: engineering evidence. User authorizes A/B-S inference, gradient checks
and one diagnostic optimizer update per model, no learning series. Upper GPU
process wall budget600s includes CUDA/FLA import, JIT, warmup, correctness and
measurements. Preserve previous experiments/checkpoints/raw records; no push.

Canonical code: src/genesis/foundation.py (A/B, explicit functional caches),
foundation_gdn.py (independent scan/block oracles, delayed official FLA adapter).
Previous EXP code remains unchanged; no migration or API replacement.

Dependency map (read-only exploration): existing foundation_costs.py supplies
shape-count oracle; foundation selection specs supply dimensions/formula; new
tests exercise new modules only. New gate runner calls the same modules; external
watchdog owns deadline/child termination; JSONL is flushed per completed item.
No dependency on prior MQAR runner, corpus, checkpoints or training procedure.

Strongest possible outcome: optimized B is executable on this SM89 and satisfies
the frozen numerical/state/resource contract. Neither quality nor an algorithmic
advantage follows. B slower than A is an admissible outcome. Missing optimized
kernel means REFERENCE_ONLY; kernel error/OOM/numerical failure stops the GPU run.

Preexisting evidence: foundation_selection_001 analytical parameter/cost estimates,
OLMo stable-serving caveat; no existing measured GENESIS A/B kernel evidence.
Missing: runtime imports, actual backend support, precision/streaming equivalence,
and synchronized whole-prototype performance. No unbounded installation or code
execution: use independently vetted official small wheel archives in isolation.

Invariants: declared GDN recurrence, scale1, key-by-value FP32 state; causal GQA
with offset mask for cached chunks; right padding is a no-op on recurrent/conv
state and positions; document reset invalidates old KV and all recurrent history;
state persistence roundtrip; same tokenizer/interface and agreed parameter counts.
Functional KV concatenation is included in end-to-end decode cost and is not
advertised as an optimized serving cache. Training activation proxy is not a
measured fit guarantee. All timings are untrained synthetic engineering workloads.

Non-goals: new architecture, natural-language quality, training/convergence,
energy claim, MoE/KDA/TTT, custom CUDA/Triton, vendor weights, publishing.
