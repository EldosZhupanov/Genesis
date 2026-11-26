# Research rules (scientific integrity)

These restate and extend the rules already in `AGENTS.md` and the preserved 2026-11-16 baseline rules. Changing them requires an explicit owner decision.

1. **Falsification First.** State what result would refute the hypothesis before running anything; design controls that can fail. Prefer the test most likely to disprove.
2. **Preregistration.** Protocol, config, metrics, thresholds, budgets and selection rules are committed and (for execution) independently reviewed *before* the run. Exploratory and confirmatory data are labelled and kept apart.
3. **Immutable historical evidence.** Raw results, failures, protocols, manifests and reports are never edited, moved or deleted. Correct by additive errata that link to the original.
4. **Reproducibility.** Every result records config, seed(s), Git SHA, source hashes, software versions, hardware, budget. Data and labels are independently recomputable.
5. **Independent verification.** Do not grade your own change only by your own criteria. Use an independent oracle/reviewer; label agent self-review as *self-audit*, never as external peer review.
6. **Source-bound approvals.** A compute authorization names an exact commit and manifest SHA256, is single-use, and is stored outside the repository's mutable text. A frozen prospective manifest with `authorization=false` is not an approval.
7. **Controlled experimental budgets.** Time, memory, tokens, steps and seeds are declared in advance. Exceeding a deadline ends the attempt as recorded (PARTIAL/NO-GO); leftover budget is not reused; no automatic retry.
8. **Baseline preservation.** Model A (dense GQA Transformer) and earlier baselines stay runnable under the same interface and protocol; any claim is relative to them.
9. **Negative result preservation.** Null, partial, failed and inconclusive outcomes are reported with the same prominence as positive ones.
10. **No post-hoc threshold changes.** Tolerances, criteria and success gates are never relaxed or re-tuned after observing data. A different threshold is a new prospective protocol with a new ID.
11. **No fabricated evidence.** No invented numbers, sources, citations, tests, hashes or statuses. Unknown is written `UNKNOWN`, `NOT_RECORDED` or `NOT_TESTED`. Citations need a primary source and version.
12. **No silent fallback.** No automatic substitution of backend, precision, kernel, dataset or hardware; a failed assumption stops the run and is recorded.
13. **No unauthorized GPU execution.** Also no unauthorized training, optimizer steps, extra seeds, cloud/paid services, downloads of weights/data. See `AGENTS.md` §5.6.
14. **No retrospective protocol manipulation.** Do not edit a protocol after seeing results, re-label exploratory as confirmatory, or reinterpret a consumed run as something else. Document scope limits (e.g. primitive PASS ≠ model PASS; CPU mock ≠ GPU evidence; parameter match ≠ compute match; one seed ≠ replication).
