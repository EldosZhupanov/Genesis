# Current state — 2026-11-17

EXP-003-Q1 qualification/controlled learning pilot completed.
Branch research/exp-003-q1-learning-pilot; basec85c194; no push.
Read research/Q1_LEARNING_PILOT.md, experiments/EXP-003/PROTOCOL_FROZEN.md,
results/EXP-003/learning_001/{RESULT,analysis,WATCHDOG}.json and
results/EXP-003/learning_audit_001/AUDIT.json.

Freeze8650fa1; rawf1a57b1. DESIGN VERIFIED; BASELINE QUALIFIED;
PILOT COMPLETED900/900steps,102.011s parent wall<600;1seed42.
Qualificationtrain17152/17152,val1072/1072,query/valuepairs128/128each.
Main fresh ID1440/1440each; primarymacroA.229261363636/B.3203125;
pairedA−B−.091051136364;conditional95%[-.197191392698,.015089119971].
Unseen CFboth6/96vs27/96; both below support-only expected.5primary.
TOPOLOGY EFFECT INCONCLUSIVE;model-level CI not estimable.
NEXT EXPERIMENT NO-GO for scaling/automatic extra training; no A or B advantage
established. Cycles/twins/conditional distributions not isolated from spectra.
One fixed relabeling does not establish token-ID robustness. Final test consumed.

Original unchangedTransformer1101888params;20balancedcycles/arm,460800tokens,
28800labels,batch16,T32. New watcher/cooperative stop/atomic checkpoint path tested
with CPU SIGTERM probe; real CUDA deadline not triggered. No runtime errors.
Peak main+evaluation157.510MiBallocated/180MiBreserved;qual132.186MiBallocated.
87postrun testsPASS,5historical optimizer cases deselected;8pre-run newtests.
Independent reviewer manuallyrecomputed labels/metrics and CPUreplayed5024queries
per arm,0mismatches. Standalone retained CPU audit also PASS11.865s.
All305preexisting hashes and197historical EXP-001/002 files remain unchanged.
No oldcheckpoint/modelsource/priorreport edits, extra seed, hyperparameter sweep,
GDN/Hybrid training or push.

Next recommendation: separate, bounded diagnosis using fixed checkpoints of why
ID lookup succeeds but unseen-binding recall fails. No new training authorized
by this handoff; freeze any future intervention and fresh appropriate evaluation.
