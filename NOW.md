# Current state — 2026-11-17

EXP-002 owner task complete; independent final documentation review PASS. Branch
research/exp-002-baseline-learning, from clean69e1f8e. No push or new training.
Read experiments/EXP-002/RESULT.md, BUILDER_HANDOFF.md and GENESIS_STATUS.md.

Unchanged Transformer1,101,888p: tiny16/16@20steps, phase2.122516s;
query pairs8/8; tiny value-permutation/overwrite0/16. Full pre-freeze suite67 PASS.
Calibration9 COMPLETE,values externally censored365s/exit124,history through800
only. No retry. Same frozen selection rule recovered curriculum256/256;
see INCIDENT_001,calibration_censoring.json and agent review.

Fresh seed42 on new24001 data:1000steps,34.393125s phase,trainpeak99.106MiB.
Primary final256/256,64/64 querycounterfactual pairs. In-domain gate PASS;
all-strata gate FAIL. Critical posthoc partitions:held-out queried bindings0/78,
overwrittenkey17/64. All900/1280. No general lookup/update or architecture claim.
Final corpus is now consumed; no further tuning on it.

Source/config5e2738b,data/seal19c9206,selectiond979cc5,
fresh weightsfc8f54a committed BEFORE first final scoring;raw finalc612de0.
Frozen audit+CPU replay1280/1280 PASS4.903481s;independent read-only agent
reparsed all labels/counts/hashes/chronology. Not external peer review.
70 protected EXP-001 files unchanged; b5a106b/f05cf81 and all old results preserved.
Ising Engine untouched; no hybrid/full/multi-seed training.

Next separate question, not started: can counterfactual training teach the same
Transformer unseen-binding and latest-write-wins generalization? Needs new
protocol/data/test and graceful timeout fix outside frozenEXP-002. Do not start
hybrid comparison or expensive seeds from this result alone.
