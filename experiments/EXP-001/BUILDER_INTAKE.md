# Memory bench Builder intake — 2026-11-16

Mode B capability with a bounded Mode C engineering pilot. Owner explicitly
requested implementation, CPU/GPU smoke and a short four-model seed42 pilot.
No multi-seed series, push, publication, external data, or large LM training.

Question: can a local-attention + delta-memory reference improve the observed
accuracy/cost/state trade-off? Strongest admissible first claim: implemented
models and measurements satisfy documented correctness/reproduction checks.
An unlearned task yields no evidence about relative architecture merit.

Existing evidence: GL0 engineering smoke; historical single-query EXP-001;
audits identifying broken SG-GDN controls, incomplete runner, task leakage risks
and withdrawn theory. This is an explicitly owner-requested new MQAR design,
not revival of the rejected SG-GDN controller. Preserve those records.

Canonical paths are listed in README.md. One delta_update implements both
ungated and gated formulas; one model/cache interface serves train, prefill,
decoding and replay. Independent grammar parser checks generator output.
RMSNorm, RoPE attention, SwiGLU; no new dependencies or custom GPU kernels.
Keep common mixer/state width; adjust active FFN widths to match parameters.

Invariants: causal output; full/chunk/token equivalence; bounded window cache
storage; fresh per-example state; correct overwrite for orthogonal keys under
ungated delta; explicit decay under alpha<1; finite numerics or retained error;
disjoint actual split contents; identical data/order/budgets across models.

Known constraints: sequential PyTorch scan is not official GDN throughput;
dense local mask is not sparse compute; state precision float32; answers are
classified at query-key positions and do not appear in the query token stream.
No claims about open-ended language generation, unlimited capacity or novelty.

Pre-work snapshot: commit119c093, branch research/exp-001-memory; external local
backup `/home/eldos/genesis_pre_exp001_pihlhy9u` includes Git bundle, patch,
98-file archive and hash manifest. No push. User's complete secondary report
is retained as RPT-002 with its exact message text/hash, not trusted as evidence.

Done: tests pass, frozen bounded pilot runs or its failures are preserved,
raw independently checked, current status/handoff complete. Stop at handoff.
