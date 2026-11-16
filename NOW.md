# Current state — 2026-11-17

Active owner task EXP-002: qualify existing Transformer learning. Branch research/exp-002-baseline-learning from clean69e1f8e. No push; no hybrid/multi-seed training.

Read experiments/EXP-002/PROTOCOL.md and README.md, research/baseline_learning_diagnosis.md. New src/genesis/{baseline_tasks,baseline_learning}.py reuse unchanged EXP-001 model and token IDs.

Pre-run67 tests PASS (41.75s), independent reviewer PASS. Source/config/analysis freeze5e2738b; data/seal commitment19c9206. Tiny COMPLETE:16/16 at20 steps, phase2.1225s;8/8 paired contexts. Value permutation0/16, overwrite0/16, novel combinations2/8: memorization only. Calibration censored by outer365s timeout (exit124):9 COMPLETE arms, values only history through800. Same frozen selection recovered:curriculum256/256; audit/reviewer PASS with censoring, INCIDENT_001. Fresh training COMPLETE1000steps/34.3931s, validation256/256; checkpoint ba1c899e. Final test now consumed:primary256/256,64/64 querypairs;in_domain=true/all_strata=false. Heldbindings0/78,overwrittenkeys17/64. CPU1280/1280 replay PASS4.9035s.

Next: freeze raw final evidence, document limited qualification and negative stress findings; final read-only report review. Selection d979cc5, weights fc8f54a. No more training in EXP-002. Budgets90/360/120/60s, init42 only, allocated cap2GiB. Tiny failure blocks progression. Preserve all negatives, do not extend conditions after outcomes.

EXP-001 remains immutable: evaluatedb5a106b, rawf05cf81,70 protected file hashes in EXP-002/PROTECTED.json. Old pilot3/1/4/0 of304 did not learn useful recall; all1216 CPU answers replayed. Old handoff/RESULT under EXP-001 for history. No Ising Engine changes.
