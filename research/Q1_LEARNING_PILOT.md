# EXP-003-Q1 — baseline qualification and controlled learning pilot

2026-11-17. Branch `research/exp-003-q1-learning-pilot`, clean base`c85c194`.
Source/config/data/protocol freeze`8650fa1`; raw evidence`f1a57b1`.
No existing model source, EXP-001/002 checkpoint, frozen data or prior report edited.

## Decision

| Gate | Result | Reason |
|---|---|---|
| DESIGN | **VERIFIED** | Fresh original-instrument replay byte-identical; independent replay agrees |
| BASELINE | **QUALIFIED** | Fresh ID1072/1072; query/value counterfactual pairs128/128 each |
| PILOT | **COMPLETED** | Fixed900/900steps, parent wall102.011167986s<600s |
| TOPOLOGY EFFECT | **INCONCLUSIVE** | A−B=−9.1051pp; conditional95% bound includes0; one trained pair |
| NEXT EXPERIMENT | **NO-GO** | No automatic scaling/extra training under the frozen success gate |

This NO-GO concerns scaling or claiming an established advantage from this pilot.
It does not prove that support structure has no effect. Robust across-training
effect remains INCONCLUSIVE independently of conditional test-noise bounds.
Directional H1 (A better by≥5pp) is unsupported. No scientific novelty claim.

## Frozen design and prospective data

[FINAL_DESIGN_REVIEW](../experiments/EXP-003/FINAL_DESIGN_REVIEW.md) closes the
original graph/data gate. Both original-design replays match SHA256
`9bb863bd7e57e949750d5d7b1cd63b88bd10455a453c8f645c71bfc3e64c6507`.
VF2 noniso, equal degrees/marginals/positions, oracle/support/leakage checks pass.
197 historical files and expanded305-file inventory remain byte-identical.

[PROTOCOL_FROZEN](../experiments/EXP-003/PROTOCOL_FROZEN.md) and
[config](../experiments/EXP-003/configs/q1_pilot_001.json) preceded optimization.
Same original Transformer1,101,888p, L2,d192,H4,FF608,V275; source unchanged.
AdamW .001/wd.01,constant LR,clip1,FP32,deterministic mathSDPA,TF32off.
Same initialization42 verified tensor-by-tensor before either arm updated.
Separate optimizers, paired A-then-B execution, fixed final checkpoint.

20complete720-example cycles/arm:14,400examples,900steps,batch16,T32,
460,800tokens,28,800supervisedqueries each. Exact full-cycle key/value/position
histograms agree. Minibatch-prefix histograms need not. Both completed all cycles.

Prospective seeds:train41031,qualification41041,exploratory41051,final41061,
fixed whole-replicate renaming41071. Key permutation[3,1,0,4,2],value[0,1,4,3,2].
All stages/arms share this renaming; no per-cycle graph changes or held leakage.
New data: [seal](../results/EXP-003/prospective_001/seal.json).

```text
development.json.gz SHA256
898895ffb8342c554c1f7b20b9022356e4de7ec41eb9b0ab6e034c9bf906bb40
sealed_final.json.gz SHA256
3b5983e132a9cb7eb3e4618d757fe9abd91451047f73fe9214faac5e535c1fb0
```

Final generation/oracle validation and independent oracle-only metric rehearsal
were mechanical, before optimization. The seal was procedural, not access-control
cryptography. Semantic templates were already known; only the noise corpus is
fresh. Models opened final only after both900-step checkpoints were saved/hashed,
at worker elapsed98.664091992s. No tuning on final; the test is now consumed.
Shared final:2000lookup sequences,192value-counterfactual sequences(96pairs),
160seen-overwrite and160unseen-overwrite. Primary656queries over8bindings.
Correlated queries/control sequences are not independent model replications.

## Baseline qualification

Fresh diagnostic model, discarded before main initialization.16common-support
cycles filtered to the13common-seen edges;8576examples,536steps. No common-held
binding appears in any qualification or main training. Independent noise for ID
validation and both control suites; separate seeds from main/final. Current query
position supervision and independent serialized-token oracles passed tests.

| Diagnostic | Measured |
|---|---:|
| Training queries | 17,152/17,152 =100% |
| Fresh ID validation | 1,072/1,072 =100% |
| Same context, query-key switch | 128/128both-correct pairs |
| Same query, one write-value change | 128/128both-correct pairs |
| Constant predictor on ID | 23.8806% |
| Key-only mode on ID | 38.8060% |
| Uniform active values / dictionary | 20% /100% |

Both controls cover all5keys (per-key counts retained). Train loss .00097099,
validation .00126194, query-control .00126718,value-control .00116487.
Qualification training+evaluations20.695920487s; peak allocated132.186MiB.
This demonstrates query-dependent in-support lookup, not unrestricted binding
generalization. Independent reviewer reconstructed all answers without our parser.

## Main paired result

| Metric | Arm A: complement C10 | Arm B: complement C4∪C6 |
|---|---:|---:|
| Steps / tokens / query labels | 900 /460800 /28800 | 900 /460800 /28800 |
| Fresh exploratory ID | 1440/1440 =100% | 1440/1440 =100% |
| ID validation loss | .0001613424 | .0001493680 |
| **Common-held macro accuracy** | **22.9261%** | **32.03125%** |
| Seen queries in mixed final lookup | 2373/2400 =98.875% | 2352/2400 =98% |
| Common-seen queries in mixed lookup | 2060/2080 =99.0385% | 2044/2080 =98.2692% |
| Same-query unseen value-change pairs, both correct | 6/96 =6.25% | 27/96 =28.125% |
| Counterfactual prediction changed | 69/96 | 53/96 |
| Overwritten focus, seen rewrite | 51/160 =31.875% | 72/160 =45% |
| Overwritten focus, unseen rewrite | 2/160 =1.25% | 0/160 =0% |

Mixed lookup also contains contexts whose other association is unseen; seen
accuracy there is not the pure ID gate. Overwrite was absent from training and
remains an OOD diagnostic. Prediction-change rate alone is not correct retrieval.

Per-binding primary counts (renamed zero-based key,value; equal macro weights):

| Binding | A | B |
|---|---:|---:|
| 0,3 | 10/80 | 26/80 |
| 0,4 | 14/80 | 35/80 |
| 1,1 | 0/88 | 3/88 |
| 2,2 | 14/88 | 8/88 |
| 3,0 | 55/80 | 0/80 |
| 3,1 | 16/80 | 0/80 |
| 4,2 | 39/80 | 55/80 |
| 4,3 | 0/80 | 79/80 |

A−B=−9.105113636pp; counterfactual both-correct difference−21.875pp.
Predeclared conditional95% noise bound **[−19.719139270,+1.508911997]pp**.
It assumes independent procedural noise across sequence templates, conditional
on the fixed trained pair. It does not estimate training-seed or token-ID
robustness; model-level interval NOT ESTIMABLE (one pair). No pseudo-replicate
p-value. Full finite-corpus scores themselves are exact. The local observation
gate also needs the bound to exclude0, so it did not pass despite a >5pp gap.

Primary competing predictors: uniform values20%, global mode12.5%, key-mode0%,
uniform per-key support-complement50%, exact dictionary100%. The50% comparator
uses knowledge of the two disallowed values per key, not a learned context rule.
Both models fall below it. Nonzero unseen scores/CF successes alone establish
neither general composition nor a spectral mechanism. One fixed renaming does
not rule out token-ID-specific training interactions. Per-binding behavior varies
strongly and cannot be collapsed into a robust B advantage.

## Resource envelope and timeout behavior

RTX4050Laptop,VRAM6,438,780,928bytes,PyTorch2.13.0+cu130,Python3.12.13,WSL2.
Full [metadata](../results/EXP-003/learning_001/metadata.json) and
[environment supplement](../results/EXP-003/learning_001/ENVIRONMENT_SUPPLEMENT.json).
Resource calibration:10warmup+20timed forward/backward steps, **no optimizer**;
p95 .03027754s, conservative total estimate240.085591s passed before optimization.
Actual parent wall **102.011167986s**, worker elapsed100.405353932s, no deadline.
Main optimizer-loop wall A33.478904520s,B33.142698030s; no speed comparison claim.
Peak allocated main+evaluation **157.510MiB**,reserved180MiB, both models resident;
not separately measured per-arm VRAM. Qualification memory reported separately.

New runner sets cooperative stop, atomically checkpoints model+optimizer states
and writes INCOMPLETE; parent separately SIGTERMs/reaps/kills within600s and
overrides a failed child verdict. Paired-step counts are retained; incomplete or
unequal work is ineligible for contrast. Unit tests exercised SIGTERM on a CPU
probe and real checkpoint serialization separately. An actual CUDA deadline/hang
was not induced; no assertion of recovery from GPU-driver hangs is made.
No actual errors, stderr empty, watchdog not expired. No retries/extra seeds,
GatedDeltaNet/Hybrid training, hyperparameter search, architecture edits or push.

## Evidence, checks and replay

Checkpoint SHA256:

```text
qualification392fba26893bb68b9d9f44f2fc671954709038b5b3076df84b827faade713afc
A ed909d5138c4ab34664937ecd1e066f995465bbd5c19fdc6396d77a69fdd022e
B bba5ccfbb357d4db1ec229a4426444dfcadd1c5347daac6ae6287030e1015982
initializationcde11e9022ef00101f9386ecbcc1bfcd91fa076dede78118df7f7abf5829bee7
```

Raw predictions, losses, checkpoints, seals and errors are retained in
[learning001](../results/EXP-003/learning_001/README.md); file hashes in MANIFEST.
86tests passed before source freeze;87after adding independent CPU-audit parser,
5historical optimizer tests excluded as outside the authorized task. Original
frozen pre-run tests restored/preserved byte-identical; new audit test in a separate
file. [Preflight](../experiments/EXP-003/LEARNING_PREFLIGHT.json),
[post-run checks](../experiments/EXP-003/LEARNING_POSTRUN_CHECKS.json).

Independent reviewer: separate parser/counts; CPU-loaded both fixed checkpoints,
0argmax differences over5024queries/arm (8.677310722s CPU replay). Retained standalone
[CPU auditor](../experiments/EXP-003/audit_learning.py) also produced
[AUDIT.json](../results/EXP-003/learning_audit_001/AUDIT.json) and both CPU prediction
files,11.864555575s including setup/IO; PASS,0mismatches,305protected hashes/source
hashes match. Neither replay trains or invokes GPU. This is independent agent
review, not external peer review.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 120s .venv/bin/python \
  experiments/EXP-003/audit_learning.py \
  --data results/EXP-003/prospective_001 --run results/EXP-003/learning_001 \
  --output /tmp/q1-new-cpu-audit
```

Use a new output directory. Exact bounded GPU replay command is in the raw README;
it was executed once here, not automatically scheduled for repetition.

## Interpretation and next question

We resolved a genuine ambiguity: the unchanged Transformer learns correct
query-dependent ID recall on5keys, yet this does not transfer reliably to unseen
bindings. There is no demonstrated directional topology advantage or new method.
Equal marginals rule out a change in unigram frequencies; they cannot equate
P(value|key), cycles, twins or other support-family effects.

No further training/scaling now. The smallest useful follow-up is a separately
specified diagnosis of why correct ID lookup fails to transfer to unseen bindings,
using existing data/weights before choosing a new
training intervention. Any new causal test, seed or altered training budget needs
a new prospective protocol and fresh appropriate evaluation; not a rescue rerun.

## GPT-6 handoff

DESIGN VERIFIED; BASELINE QUALIFIED; PILOT COMPLETED900/900 in102.011s<600.
Primary macro A22.9261%,B32.03125%,A−B−9.1051pp,conditional95%[−19.7191,+1.5089]pp.
ID1440/1440each; unseen value-CF6/96vs27/96. Both below support-only expected50%.
TOPOLOGY EFFECT INCONCLUSIVE; model-level CI not estimable; NEXT EXPERIMENT NO-GO
for scaling/automatic training. CPU replay5024queries/arm,0mismatches;305old hashes
unchanged. One seed/no novelty/no push. See protocol, raw evidence and CPU auditor.
