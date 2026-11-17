# EXP-003 Q1 — topology-controlled binding design (DRAFT)

This is a **prospective draft**, not permission to train or an immutable neural
experiment preregistration. This task runs CPU graph/data checks only. Generated
cases are exposed design fixtures, not a sealed final test. Base: `4b3e1da`.

## Question and scope

Can support topology change unseen-binding recall of the unchanged Transformer
when all one-token/position/label marginals and delivered training work agree?
This is one-hop binding recombination, not arbitrary program composition.
Joint key–value frequencies cannot agree: the manipulated graph is their support.
Therefore the design cannot isolate topology from **all conditional-frequency
learning**, nor attribute an effect specifically to lambda2.

## Graphs, fixed before any learning

Active K=V={0,…,4}; no isolated symbols. Both graphs are connected 3-regular,
10 vertices,15 edges. A removes `(i,i)` and `(i,i+1 mod5)` from K5,5 (a C10).
B removes all four edges on rows/columns0,1, and `(i,2+(i-2+z) mod3)` for
i=2,3,4 and z=0,1 (C4 plus C6). Require exact bipartition-preserving VF2
nonisomorphism, unequal normalized spectra and exact C4 counts. Record uncolored
isomorphism too. No use of adjacency-array inequality as a proof.

Record normalized and combinatorial Laplacian lambda2 separately, components,
all simple-cycle length counts, cycle-space dimension, twins and unordered/cross-
part shortest-path distributions. Equal distance distributions are an additional
control, not a requirement obtained by discarding inconvenient observed outcomes.

## Canonical data path

`graph_design.py` imports only stdlib/NumPy/NetworkX. No torch or optimizer.
Existing token IDs are kept: WRITE1,QUERY2,keys3..7,values131..135,noise259..274;
model vocabulary stays275. Two distinct keys are written, values may repeat.
Exactly two query labels at current query-key positions; answer tokens are not
inserted into queries. All writes precede queries. Independent grammar parser
must recompute every answer (including latest-write-wins).

Each balanced training cycle enumerates every ordered pair of allowed edges
whose keys differ:15×12=180. Cross both query orders and both layouts:
720 sequences,32 tokens,2 labels each. Write starts/query-marker starts:
`(0,6)/(24,30)` and `(3,12)/(22,28)`. Identical noise stream and shared index
permutation are used across arms. Consequently every edge occurs96 times/cycle;
key/value frequencies, labels and token-by-position histograms match exactly.
This equality holds over complete cycles, not every arbitrary minibatch prefix.
No with-replacement training sampler or independent early stopping is permitted.

Validation uses the same permitted support with domain-separated noise, no exact
input overlap. Repeated bindings across train/validation are intentional ID.
No validation/test adaptation is performed in this feasibility task.

## Common evaluation and leakage rules

Both arms receive **the same bytes and labels**, not independently sampled tests.

1. Shared lookup test enumerates20 ordered distinct-key choices×25 value choices
   ×2 query orders×2 layouts=2000 sequences/4000 labels, all possible bindings.
   Seen cells are positive controls, not claimed unseen examples.
2. Primary unseen stratum: queried pair absent in **both** training graphs and
   other association present in **both**. All8 common-held pairs must occur.
   Report per-binding macro accuracy; do not silently weight more frequent keys.
3. Explicit same-query counterfactuals change exactly one write-value token and
   the correct answer. Both values are common-held. Feasible for abstract keys
   0,2,3 only; the coverage limitation is retained. Pair score requires both
   answers correct. These cases are correlated, not independent trials.
4. Separate overwrite_seen / overwrite_unseen suites: two initial associations
   from a common perfect matching, then rewrite one key to a different value.
   The seen suite uses a second edge-disjoint common matching; the unseen suite
   uses common-held diagonal pairs. Both query orders, initial write orders and
   layouts are balanced. Same32 tokens and2 queries; three writes rather than two.
   Overwrite is an OOD diagnostic because training has no overwrites.

Hash exact token inputs across train/validation/evaluation. Binding leakage is a
different check: no training write may be a graph nonedge; primary queried pairs
must be nonedges of both graphs. Such pairs necessarily appear as facts **in
the evaluation input**—that is the recall task, not training leakage.
Identical evaluation across arms is intentional. Do not use EXP-001/002 tests.

## Relabeling and planned budgets

Freeze independent key/value permutations **once per complete replicate**, shared
across both arms and all cycles/splits. Never draw arbitrary per-cycle renamings:
their union could train the held bindings. Validate10 fixed permutations1101..1110,
including graph isomorphism to original, preserved nonisomorphism across arms,
support, frequency, oracle and leakage checks. Fixtures seed31003; namespaces
separate train/validation/lookup/counterfactual/overwrite. These are exposed
development fixtures; a future final seed must be frozen separately.

Proposed future per-arm work:20 complete cycles=14,400 examples,460,800 tokens,
28,800 supervised queries; batch16,900 optimizer steps. Same existing Transformer
1,101,888p,2layers,d192,4heads,FFN608,V275; same AdamW,clip,precision/device,
initialization, batch index permutation, logging and checkpoint rule. Fixed final
checkpoint; no early stop. The checker compares every declared budget field.
Equal operation shapes are a compute proxy; **GPU time, energy and VRAM have not
been measured or proven equal**. Record them in any future approved learning run.

Possible later inference design:10 paired blocks, independently frozen relabeling
and initialization per block; both arms use the same initialization within block.
This estimates variation over the joint relabeling/initialization distribution,
not separate variance components. No runs are launched here. Estimate actual cost
with a separately approved qualification before fixing an affordable run count.
An incomplete block cannot be compared as though both consumed equal data; retain
the censoring/failure instead of extending only one arm.

## Hypothesis draft and competing explanations

Candidate H1: A (larger normalized lambda2) improves common-unseen per-binding
macro accuracy over B by at least5 percentage points under the fixed work budget.
This direction/threshold must be frozen before a future run, not selected from
its result. A difference alone supports a **support-family effect**, not a lambda2
mechanism. Need paired block inference, uncertainty and random-label controls.

Required learning qualification: fresh ID recall/query-dependent controls before
interpreting an unseen difference. Required competing predictors: marginal mode,
per-key training-frequency mode, uniform support-complement predictor (expected
1/2 on unseen bindings), and exact dictionary oracle. A deterministic predictor
that ignores context cannot answer both sides of a same-query value-change pair;
this bound does not apply to two independently randomized predictions.

Require a directional unseen contrast robust to relabeling and a corresponding
content-sensitive counterfactual contrast; retain key-wise failures/overwrites.
Missing ID learning, prior-only success, label-sensitive contrast or a zero/negative
paired effect defeats the proposed interpretation. Do not call p>threshold proof
of equivalence. A clean null/negative result is a valid outcome.

## Remaining confounds and stop gates

Cycle counts, twin neighborhoods, singular vectors/eigenvalues, higher-order
cooccurrences, automorphism groups and feature-based shortcuts co-vary. Single-
token margins and distances do not remove them. Fixed positions and A=2 limit
external validity; repeated full support cycles do not model natural language.
More graph families or a new intervention are needed to isolate spectral causes.
Counterfactual eligibility3/5 and nonuniform primary test weights are disclosed;
per-binding macro averaging is specified prospectively.

Stop design if isomorphic, marginals mismatch, spectra agree, no shared heldout,
oracle/leakage/relabeling failure or planned budgets differ. Do not weaken a gate
after failure. GO means **data-design feasibility only**. Neural training remains
NO-GO until baseline qualification, graceful-timeout repair outside frozen EXP-002,
an approved bounded protocol, independent pre-run review and a fresh test seal.

## CPU feasibility execution

Before the recorded run: freeze instrument/draft and obtain read-only review.
Budget: at most120 seconds for graph/data audit; no neural training/GPU work.

```bash
.venv/bin/python -m pytest -q \
  -k 'not test_small_batch_can_be_fitted and not test_runner_persistence_timeout_and_no_overwrite'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 120s \
  .venv/bin/python experiments/EXP-003/graph_design.py \
  --output results/EXP-003/design_001
```

Output must be a new directory. Record commit/source hashes, environment, seed,
counts, raw graph descriptors/corpus hashes, preservation and review. Reproduce
to a fresh directory; design.json must match exactly, spectra tolerance1e-10.
The two deselected legacy test functions execute neural optimizer steps (four
parametrizations plus one runner test). User forbids training in this task;
all other regression tests, including graph/data tests, are run. No frozen test
is edited to remove this behavior. Forward/backward correctness checks do not
perform optimizer updates or create experiment checkpoints.
