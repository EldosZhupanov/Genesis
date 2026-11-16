# SG-GDN / Antigravity audit — 2026-11-16

**Mode A: falsification-first triage. Verdict: NO-GO for training from the current
EXP001 document; NARROW the architectural claim.** This is not evidence that all
surprise-controlled memory is ineffective. No training or GPU experiment was run.

All five files in `/home/eldos/ising_engine/GENESIS_LAB_RESEARCH/` were read:
`sources.md`, `architecture_comparison.md`, `research_hypotheses.md`,
`experiment_001.md`, `notebooklm_status.md`. They remain unchanged. Their
[SHA-256 manifest](../results/antigravity_audit_001/source_hashes.json) pins the
reviewed versions. The executable document is preserved as an
[input snapshot](../results/antigravity_audit_001/experiment_001.input.txt).
This is a retrospective audit, not a preregistered experiment.

The literature register is useful: it separates mechanisms, limitations and
research directions. But reading the whole register is not independently
reproducing its numerical claims. The primary-source checks below target the
closest prior art and decisive claims, not every number or license in 23 cards.

## Claim audit

| Claim | Evidence / counterexample | Status |
|---|---|---|
| Full runnable four-model experiment exists | EXP001 line 76 promises it; the sole Python block defines component blocks only. All four advertised full model classes, data generators and training/evaluation runner are absent. | FALSIFIED for this artifact |
| Parameter budgets are matched | No assembled models/counts; FFN widths still need calibration. Hypotheses use ±2%, experiment ±3%. | UNVERIFIED |
| Default CBP recovers plasticity | Line 393 rounds `192 * .001` down to zero, on every call; there is no fractional accumulator. | FALSIFIED for default replacement behavior |
| Selected incoming weights are reinitialized | Lines 397–398 initialize an advanced-indexed copy. A forced replacement leaves both original incoming matrices unchanged. | FALSIFIED |
| Zero outgoing weights guarantees no output jump | Lines 399–400 remove an existing neuron's contribution. Deterministic witness changes output by 15.71221923828125. | FALSIFIED |
| 21.33× inference-state reduction is established | Byte counter omits momentum matrix and running-error scalars. Corrected hypothetical count is about 16× under the same bf16 assumptions; this is not measured VRAM. | FALSIFIED as stated |
| Constant-memory inference is implemented | Attention constructs dense T×T scores before masking. State is reset on every forward; no streaming/cache API. | FALSIFIED for provided code |
| κ=0 is a faithful Gated DeltaNet + SWA ablation | Momentum remains; even with momentum zero the recurrence differs from GDN. Scalar counterexample below. | FALSIFIED |
| Surprise suppresses irrelevant distractors | Irrelevant unpredictable noise can have greater write probability than a predictable important binding. | General implication FALSIFIED; task benefit INCONCLUSIVE |
| Spectral plasticity recovery is implemented/proven | Effective rank is measured; controller touches FFN neurons, not fast-memory singular values. Higher rank need not mean better recall. | UNVERIFIED |
| All gradient-trained nonstationary memories must lose plasticity | Nature paper reports empirical settings, not this universal theorem about every architecture/sequence. | UNSUPPORTED generalization |
| Broad architectural combination is novel | Close published mechanisms and frameworks already exist; exact normalized-gate variant not established as new or duplicated. | INCONCLUSIVE |

`PREREGISTERED/FROZEN` in a header is not evidence of a pre-observation freeze.
At audit time the directory was untracked. That does not prove no external record
exists; no such record was supplied. Preserve originals and make a prospective
amendment with an executable/config hash before any new hypothesis test.

The protocol also needs one consistent primary endpoint: H2 prose and the final
acceptance table disagree about matching versus beating Transformer. Failure to
reach p<.01 is insufficient evidence, not proof of falsity or equivalence. Define
effect margins, paired unit, multiplicity and uncertainty before observing data.
Parameter matching alone is not compute matching. The simplified SSM is not a
faithful implementation of Mamba-2; described positional/Conv1d components are
missing from the supplied blocks.

## Executable falsification

Run, from `/home/eldos/genesis_lab`:

```bash
.venv/bin/python tools/audit_antigravity.py
```

The tool executes the reviewed, hash-checked snapshot locally; it is not a safe
loader for arbitrary external Markdown. No optimizer step, backpropagation or
GPU is used. [Recorded findings](../results/antigravity_audit_001/findings.json):
zero default replacements; one forced replacement with unchanged incoming
weights and a nonzero output jump; four missing model classes.

For one-dimensional S=k=1, v=0, α=β=1/2, μ=0:

* supplied update: αS + β(v−Sk)k = 0;
* canonical GDN: αS(1−βk²) + βvk = 1/4.

This difference is algebraic, not floating-point noise. Changing the recurrence
could define a variant, but it must not be labeled an identical baseline.

At batch=1, N=1024, d=128, H=4, head dimension=32, W=32, assuming **all persistent
state elements are bf16**, per layer:

* Transformer KV: 524,288 bytes;
* reported hybrid: 24,576 bytes (local KV plus S);
* S + momentum + local KV + running-error scalars: 32,776 bytes;
* ratio: 15.9961, excluding parameters, activations, workspaces and allocator.

This is a lower-level state accounting comparison for a future streaming
implementation, not a measured memory saving by this dense-mask code. State
precision may need to be higher; that changes the ratio.

With base logit=0, running error=1, κ=1.5 and bias=1, error=0 gives write gate
0.1050, whereas error=100 gives 0.6225. Prediction error does not identify relevance.
Also β=0 does not preserve memory if α<1 or old momentum remains. These
counterexamples refute guarantees, not the possibility of learned task benefits.

## Closest prior art and what it changes

| Primary source | Overlap / implication | Review depth |
|---|---|---|
| [Gated Delta Networks, ICLR 2025](https://arxiv.org/html/2412.06464v3) | Gated delta update, forgetting, filtering and hybrid local attention already exist. Input-derived gates enable the paper's parallel formulation. | Relevant equations and hybrid/algorithm sections |
| [Titans, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf) | Surprise-driven gradient memory, momentum, forgetting and attention. For linear memory with squared error, the gradient is (Sk−v)kᵀ. | Relevant memory-update mechanism |
| [TTT layers, ICML 2025](https://proceedings.mlr.press/v267/sun25h.html) | Hidden state as a learned model updated at test time; correct publication venue/year, unlike ICML 2024 in the register. | Publisher metadata and abstract |
| [MIRAS, 2025 preprint](https://arxiv.org/abs/2504.13173) | Framework for memory architecture, objective, retention and optimizer; missing from the original register. | Abstract / framework scope |
| [ATLAS, ICML 2026](https://proceedings.mlr.press/v306/behrouz26b.html) | Memory capacity and management; relevant missing comparator. | Publisher metadata and abstract |
| [Nested Learning / Hope, author research overview](https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning/) | Multi-timescale optimization and continual memory; follow the linked paper before making an exact-equivalence claim. | Author overview, not full proof audit |
| [Fostering Event Compression using Gated Surprise, 2020](https://arxiv.org/abs/2005.05704) | Surprise-gated recurrent state updates predate this proposal. Different architecture/tasks. | Abstract |
| [ReSuME, AACL-IJCNLP 2026](https://aclanthology.org/2026.aacl-long.19/) | Normalized reconstruction-error gating for episodic memory. External agent memory is not the same as internal GDN fast weights. | Publisher abstract |
| [Loss of plasticity, Nature 2024](https://www.nature.com/articles/s41586-024-07711-7) | Empirical motivation for continual backpropagation; not a theorem forcing rank collapse in this memory. | Article mechanisms and scope |

Broad surprise-gated memory novelty is therefore unavailable. The exact
EMA-normalized, state-dependent gate remains a candidate variant, not an earned
contribution. Because its gate depends on S, the input-only affine/chunked GDN
algorithm cannot simply be assumed to apply unchanged. Measure that overhead;
this observation is not a theorem excluding every parallel implementation.

## Next smallest question / stopping rule

First finish the existing GL0 **baseline learning qualification** named in NOW.
GL0 HGM (local attention + GRU) and this SG-GDN are different models; their
results must not be merged.

If that prerequisite succeeds, isolate one question: **does residual-dependent
write control improve held-out overwrite recall over the same correct GDN with
input-only gates, at matched total cost, including the controller?**

Use predictable and unpredictable irrelevant distractors as a hostile control;
otherwise novelty may be confused with relevance. Do not add momentum, CBP,
spectral interventions and new tasks simultaneously. Freeze a future protocol
only after runnable baselines and task labels pass independent checks. No pilot
outcomes, novelty or performance advantage are claimed by this audit.

Independent read-only agent review independently found the missing models, zero
replacement, indexing bug, recurrence mismatch and memory omission. This is an
agent review plus executable counterexamples, not external peer review.
