# GPT-6 handoff — prior art audit, 2026-11-17

Base `068c33f`; branch `research/prior-art-novelty-audit`; no training or push.
Full report: [PRIOR_ART_AUDIT.md](PRIOR_ART_AUDIT.md).
Versions/code SHAs/access limits: [registry](literature/prior_art_audit_20261117.json).

- Seven primary works checked through main text/methods. OpenReview recall title
  maps to **Revisiting associative recall in modern recurrent models**, arXiv
  2508.19029v2; forum inaccessible. PNAS SI blocked; author appendix used.
- **Known:** MQAR; GDN selective updates; GDN-H1/H2 with SWA; query feedback
  Q-Delta. Wu et al. ICML2025 **Appendix G excludes 10% variable–number pairs**.
  Current Zoology includes forgetting and compound-key recall. Newer preprint
  2609.16183 already isolates convolution/transition/decay and distance curriculum.
- Thus broad EXP-003 counterfactual/overwrite learning is `REPLICATION`;
  same-layer fusion is at most `INCREMENTAL`, Core-1 advantage `UNVERIFIED`.
  **No hypothesis earned POTENTIALLY_NEW.** This does not rule out future novelty.
- EXP-002 is unchanged: primary256/256, query-pairs64/64, **held-out queried
  bindings0/78, overwritten-key17/64**. One small regime/seed; no general lookup
  rule or ranking against optimized external models. Test already consumed.
- Three narrower questions: **Q1** degree-matched binding-support geometry;
  **Q2** Q-Delta contraction vs retained associations; **Q3** certified skip of
  nonzero GDN updates with total overhead counted. Q1/Q2 `INCREMENTAL`, Q3
  `UNVERIFIED`; no implementation authorized by this audit.
- Recommended next: Q1 data-design feasibility, then a separate frozen protocol.
  K4,4 minus perfect matching is unique up to relabeling: old four-key setup
  cannot yield the desired topology contrast. A larger alphabet needs fresh
  baseline qualification. Do not mix three questions into one experiment.
- Q-Delta error-contraction theorem is conditional and does not imply whole-state
  nonexpansivity; report supplies a 2D counterexample to that stronger reading.
  Stable maps alone do not establish better recall. Q3 bound applies only to
  fixed features/isolated linear readout, not an entire autoregressive LM.
- Official code != independent replay. GDN license is NVIDIA-NC, no released
  pretrained weights; loader differs from paper. Q-Delta and P6 tree licenses
  not found. No external numerical result was reproduced here.

Preservation and independent read-only review PASS are recorded in
[audit checks](literature/prior_art_audit_checks_20261117.json).
Frozen EXP-001/002 remain authoritative. No new architecture or training started.
