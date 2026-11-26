# After model Gate004 CPU preparation — next decision, 2026-11-26

**GO_DESIGN_ONLY / NO-GO_PRE_RUN. Do not request or execute GPU on this manifest.**
Read FOUNDATION_MODEL_GATE004_PREPARATION.md and the frozen design protocol.
Accepted small FP32/BF16 primitive GO is intact; full model A/B GPU NOT_TESTED.

1. Investigate inherited scale-S B full/token finite-precision discrepancy under
   the existing criterion. Use fixed weights/inputs and per-operation observations
   to locate projection/conv/qk-normalization/state/output-norm amplification.
   FP64-tensor diagnostic is informative but mixed-gate and not a complete proof.
   Preserve original36element failure; do not widen tolerance after observation.
2. Design a separate CPU precision-ablation/error-budget protocol, keeping model
   parameter shapes/architecture fixed. CPU BF16 errors (B logits relativeL2 .08744,
   selected b-gradient .34456) require justification or a prospective precision
   policy correction before GPU. Explain weight/input versus activation rounding
   and per-layer accumulation; no universal conclusion from one random model.
   Any correction gets a new source/protocol/amendment and independent review.
3. Only after numerical contracts are resolved, finish a GPU-capable runtime with
   owned A/B workers, CUDA-first native intake, official dependency/dispatch check,
   exact specialization logging, first-failure/finalizer reconciliation, source-
   bound external approval and exclusive NEW claim. Current execute refuses.
4. Revisit new H8/K64/V64/null-state/length-specific JIT/autotune count and actual
   activation/attention/GDN memory assumptions. Current2GiB/2400s is a draft, not
   certified. Narrow the matrix or justify a new owner budget prospectively;
   no inherited primitive ceiling or automatic expansion.
5. Require actual-entrypoint CPU mock coverage of the finished GPU execution
   orchestration and independent exact source-bound PASS_PRE_RUN. Then and only
   then request separate authorization for one campaign, with manifest SHA256.

No Gate004 GPU launch, full-model optimizer/training, extra seeds, BF16 primitive
replay, cloud work or push was performed. A remains mandatory baseline and viable
alternative; this arithmetic diagnostic neither proves nor disproves B's eventual
quality/efficiency. Histories, claims, failures, checkpoints and old caches remain
immutable. This proposal does not authorize the listed future work automatically.
