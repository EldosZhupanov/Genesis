# EXP-002 incident 001 — calibration process censored

2026-11-17. The fixed outer `timeout --kill-after=5 365` terminated the
calibration process with exit124 (tool session98120). The process did not finish
its phase-level metadata or write selection.json. The internal360s deadline did
not ensure graceful artifact completion within the parent limit. This is an
instrument lifecycle defect; it is not a failure of the Transformer mathematics.
No training budget was extended and no arm was retried.

Nine COMPLETE result records survive. The tenth `values` arm has only its
periodically saved history through step800; this is a lower bound on executed
steps, not the exact completed count. No final checkpoint or final validation
record survives for that arm. Its intermediate validation must not be treated as
an eligible final score. All original history, metadata and progress stay intact.

Selection was recovered by applying the **unchanged preregistered rule** to the
nine persisted COMPLETE records: maximum final validation accuracy, earliest
candidate index on ties. `curriculum` (index6,256/256) wins. The recovery performs
no model training or evaluation. `all_complete=false` and calibration_records=9;
the censored arm is separately retained in calibration_censoring.json.

This record does not amend thresholds, data or selection. The frozen auditor
verifies the nine complete jobs and selection; a read-only reviewer additionally
checks censoring and the absence of a values-arm checkpoint. Commit selection
before fresh training and fresh weights before final-test opening, as planned.
The final test is still procedurally sealed at recovery time.

Future runners should allow bounded persistence time outside the search budget
and save completion state incrementally. That engineering change is **not**
applied to this frozen run. Exact parent wall time and unpersisted steps are
unknown; only the configured timeout and observed exit code are recorded.
