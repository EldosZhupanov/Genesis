# GENESIS LAB 0 intake — 2026-11-16

Mode B: an end-to-end research capability, not confirmation of a new architecture.
Owner requests /home/eldos/genesis_lab and four comparable memory architectures.
Success: canonical generator, four trainable causal models, invariant tests,
bounded paired smoke training/evaluation, retained failures and auditable artifacts.
Stop: handoff after technical validation; no unbounded model search or large training.

Question for subsequent research: does a learned gate combining local attention
and GRU state improve delayed associative recall over simpler controls, when
parameter counts and training examples are matched? That is not the same as
matching compute. No superiority or scientific novelty currently established.

HGM object: m_t=GRU(x_t,m_{t-1}), a_t=causal window-attention block(x_<=t),
g_t=sigmoid(W_g[a_t;m_t]+b_g), y_t=LayerNorm(g_t*a_t+(1-g_t)*m_t).
Our residual blocks add x to both branches. Two stacked blocks by default.
Both branches run. This gate neither selects execution nor updates GRU memory
itself; GRU has its own reset/update gates. Thus this is a limited, explicit
interpretation of the broad proposal, not a controller that decides all five
memory policies in the user's sketch. Learned conditional execution is future work.

SSM: h_t=a_t*h_{t-1}+(1-a_t)*tanh(Bx_t),
a_t=exp(-softplus(Dx_t)*softplus(rate)), output=sigmoid(Cx_t)*h_t.
Diagonal vector state, eager Python scan. Not Mamba, Mamba-2, Titans or DeltaNet.

Canonical paths: genesis_lab/data.py, models.py, run.py, analyze.py. No other
solver implementation; Ising Engine is not a dependency. No previous failed
DC-003 hypothesis is renamed: this is an explicitly requested new neural-memory
project, and the prior SIFT result remains closed.

Invariants: no future attention, no state across unrelated samples, oracle-checked
labels, fresh random assignments, disjoint RNG stream namespaces, no answer in
query suffix, paired examples across models/seeds, finite gradients, fixed output
vocabulary, immutable run directory and artifact hashes, parameter counts from
actual trainable tensors. Ordinary same-config reproducibility is tested; cross-
hardware bitwise identity is not promised.

Observed hardware: RTX4050 Laptop,6141MiB VRAM,WSL8.7GiB RAM. Python3.12 environment
created locally, pinned PyTorch/Numpy/Pytest installed from existing uv cache.
No downloads of training corpora or pretrained weights. Small smoke models precede
one-million-parameter draft. Storage JSON and JSONL/CSV-compatible data is sufficient;
SQLite/Parquet, Rust orchestration and CUDA kernels have no measured need yet.
