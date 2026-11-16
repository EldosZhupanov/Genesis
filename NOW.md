# Current state — 2026-11-16

GL0 technical qualification COMPLETE. Four reference models, 18 passing tests,
12/12 completed CUDA runs, audited metrics and 480 reproduced checkpoint predictions.
The run took 37.902 seconds including process startup; no training remains running.
Memory skill or architecture superiority is NOT established (0–8.33% accuracy,
only eight examples per length and three initialization seeds).

Evaluated source/config: 828b3d3. Raw evidence: f30f002. Protocol remains immutable:
[research/PROTOCOL.md](research/PROTOCOL.md). See [results](research/GL0_RESULT.md)
and [frozen handoff](research/HYPODIVE_BUILDER_HANDOFF.md).

Next single question: can the attention baseline learn fresh key/value bindings
at the training length, rather than memorize fixed examples or guess values?
Write a separate bounded qualification protocol with fresh train/eval streams,
fixed data budget and shuffled-query control before running it. Require that
baseline qualification before interpreting HGM comparisons or length transfer.
The 1M-parameter / 10-seed pilot config is an UNRUN draft, not an approved claim
protocol. No Rust/CUDA kernel work is justified by this smoke.

Existing Ising Engine experiments remain separate and unchanged. No recurrent
scheduled literature job, remote repository, or publication is configured.
