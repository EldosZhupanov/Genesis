# EXP-003-Q1-LEARNING-001 — prospective protocol

Date2026-11-17. Base c85c194. Config: configs/q1_pilot_001.json. Freeze this
protocol, instrument, config and data seal in Git before the first GPU operation.
No EXP-001/002, original design instrument, checkpoints or old reports are edited.

## Question, arms and estimand

Does allowed binding-support structure change unseen-binding recall of the
unchanged 1,101,888-parameter Transformer? A=complement C10, B=complement C4∪C6.
Both are connected3regular5+5/E15. This is a support-family intervention:
cycles, twins, P(value|key) and spectrum co-vary. No isolated lambda2 claim.

Primary: macro accuracy over eight common-held bindings, only lookup queries
whose other association is common-seen. Compute A−B, equal weight per binding.
H1: A−B≥0.05. Fixed final checkpoint, no early stopping/model selection, one
initialization42, one fixed whole-replicate key/value permutation41071.

## Data freeze and exposure

Generate with unchanged graph_design.py; domain-separated seeds train41031,
qualification41041, exploratory41051, final41061. One fixed renaming is shared
by all arms, stages and splits. Main training20complete720-example cycles/arm;
batch16, T32,900steps,460800tokens,28800querylabels. Noise and batch-index
permutation matched across arms, exact whole-cycle position/marginal frequencies.
Supervision at current query-key token, no next-token shift. Loss over full275
vocabulary, not restricted to the five values.

Separate JSON-gzip files: training/exploratory/qualification bundle and prospective
sealed final suites. SHA256 and exact sample-input hashes recorded before training.
Every label independently checked by grammar oracle; no exact input intersections
between development, qualification, training, validation and final splits; no
common-held writes in any training stage. Repeated allowed bindings in ID
validation are intentional. Final corpus uses fresh noise, but the enumerated
semantic templates and graph family are known: not an independent graph holdout.
Procedural seal, not cryptographic access control. Instrument may validate labels
at preparation; no model evaluates final until both final checkpoints are saved
and hashed. No use of final for qualification, tuning or budget calibration.

## Shared unchanged model and optimizer

MemoryLM(ModelConfig(transformer,V275,d192,L2,H4,FF608,window32)). Causal global
attention/RoPE/RMSNorm/SwiGLU, original source unchanged. AdamW(lr.001,wd.01,
betas.9/.999,eps1e-8), constant scheduler, clip norm1, FP32; deterministic
algorithms, TF32 off, math SDPA, two CPU threads, CUBLAS_WORKSPACE_CONFIG=:4096:8.
No compile, mixed precision, architecture changes, sweeps or extra seeds.

## Baseline gate, independent from main initialization

Fresh diagnostic model starts from42, then is discarded. Filter16complete cycles
to pairs from the13 common-seen edges:536examples/cycle,8576examples total,
536optimizersteps,batch16. All training bindings allowed in both arms. Fresh ID
validation uses independent noise and same common support. Fixed536steps; train
and validation evaluated at the end. Two separate controls:

1. Same context, swap query keys at the same positions, different target values.
2. Same query, replace one write value with another common-seen allowed value.

Use at most128 deterministic pairs/control, covering all five keys where eligible.
Pass iff train/validation query accuracy≥.95, both-correct for query-switch and
value-change pairs≥.90, and validation accuracy exceeds measured constant and
key-mode predictors by≥.20. Report oracle100%, random.20 and key-mode accuracy.
No tuning/retry if failed. Final held suites never opened; pilot statusINCOMPLETE,
baselineFAILED, topologyINCONCLUSIVE, next topology-learningNO-GO pending diagnosis.

## Resource gate and hard stop

One CUDA process total hard cap600seconds **including calibration, qualification,
both arms, diagnostics and evaluations**. This is stricter than only counting A/B.
Before optimization:10warmup+20timed forward/backward steps, no optimizer updates,
synthetic random input, same shape. Estimate twice the measured p95 step cost
times2336 total planned optimizer steps +90seconds fixed reserve; include elapsed
warmup/startup. If estimate exceeds550seconds or peak allocated>2GiB or no CUDA,
do not train. Report resourceNO-GO; any reduced symmetric protocol requires user
approval and a new prospective record, not an automatic step reduction.

Worker stops issuing work at550seconds, reserving30seconds for snapshots/IO.
Parent sendsSIGTERM at580, kills/reaps no later than600. Handler sets a flag;
ordinary code checkpoints outside the signal handler, with atomic file rename.
Before timeout each loop logs steps; finally saves model+optimizer state and
INCOMPLETE, errors/traceback and partial predictions. Parent independently writes
WATCHDOG.json and forces overallINCOMPLETE if process fails/expires, even if child
does not save. Partial/corrupted checkpoints are never promoted to complete.

Main models restart from identical42-state; separate AdamW states. Each paired
iteration executes A then B with identical step indexes. Never extend only one arm.
Stop checks at paired boundaries; interruption inside a pair can leave step counts
different, so retain both but prohibit contrast. If a stop occurs midcycle, that
partial run is INCOMPLETE and not a balanced-cycle comparison. No retries.

Log loss each45steps; exploratory ID evaluation at450 and900, no adaptation.
Save checkpoint states/hashes and fixed shared init hash. Before final opening,
both arms must complete900steps and have final ID accuracy≥.95. Otherwise preserve
failed qualification and keep final unopened. Checkpoint/IO costs are included.

## Final metrics and competing predictors

Report all per-binding counts, primary macro, own-seen and common-seen accuracy,
sequence exact match, key/query distance breakdown, training/validation losses,
same-query value-counterfactual both-correct/change rate, overwrite focus accuracy.
Store raw independent predictions for both arms on the same final bytes.
Baseline comparisons: global label mode; per-key training mode; value-uniform.20;
per-key uniform training-support-complement (expected.5 on common-held); dictionary
oracle1. Context-blind deterministic predictor cannot get both sides of a value
counterfactual pair correct; independently random predictions can, so no zero
bound is attributed to them.

Primary paired conditional95% bounds use weighted Hoeffding over independently
generated noise in lookup sequences, with fixed trained models and fixed semantic
templates. For sequence i primary mass w_i=sum(1/(8*n_binding)) over its primary
queries, contribution to A−B lies in[-w_i,w_i]. epsilon=sqrt(2*log(2/.05)*sum(w_i²));
clip contrast±epsilon to[-1,1]. Individual-arm bound uses epsilon/2. This relies
on procedural RNG draws being independent noise, gives no model-seed interval and
does not treat queries as independent model replications. Full finite-test scores
are exact descriptive values. Model/population robustness interval: NOT ESTIMABLE
(one trained pair). No p-value using hundreds of labels as model replicates.

TOPOLOGY EFFECT OBSERVED (local descriptive) only if |gap|≥.05 and conditional
bound excludes0, both ID gates pass, and counterfactual both-correct contrast has
the same sign. Negative sign contradicts directional H1. NOT OBSERVED if |gap|<.05
(not equivalence); otherwise INCONCLUSIVE. Every classification retains the
single-initialization/token-ID limitation. Fixed renaming plus graph/data invariants
cannot rule out initialization-specific token effects; require separate future
paired relabeling/seed replication, never assert robustness here.
Regardless of that local label, robust_topology_effect is always INCONCLUSIVE for
this one trained pair. No automatic additional seed is authorized.

NEXT EXPERIMENT GO means only separately budgeted replication if local observed
contrast survives all gates; otherwise NO-GO for scaling/advantage claims. Failure
or null is retained; no threshold, data or endpoint changes after final opening.

## Reproducibility and prospective review

New run directory, no overwrite. Record Git SHA/dirty flag, source/protocol/config
hashes, datasets, initialization and checkpoint hashes, PyTorch/CUDA/GPU/VRAM,
wall time/peak allocated+reserved, commands, tests, errors, source preservation.
Independent read-only agent reviews frozen instrument before execution and raw
predictions/metrics before handoff. Frozen records corrected only by amendment.
