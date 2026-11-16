# Prior-art intake — 2026-11-16

These primary sources constrain our claims. This is a targeted search, not an
exhaustive priority search. No reproduction of their models/benchmark numbers.

| Work | Verified source | What it already covers / implication |
|---|---|---|
| Titans — Behrouz, Zhong, Mirrokni | [NeurIPS2025 paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf), DOI10.52202/085713-3786; arXiv2501.00663 | Neural long-term memory with attention and test-time memory updates. HGM here does NOT implement Titans' test-time learning. Memory+attention alone is no novelty claim. |
| Mamba-2 — Dao, Gu | [ICML2024 / PMLR235:10041–10071](https://proceedings.mlr.press/v235/dao24a.html), arXiv2405.21060 | Structured state-space duality and hardware-efficient selective SSMs. Our scalar diagonal eager recurrence is NOT a faithful reproduction or performance baseline for Mamba-2. |
| Gated Delta Networks — Yang, Kautz, Hatamizadeh | [ICLR2025 official code](https://github.com/NVlabs/GatedDeltaNet), [full arXiv v3](https://arxiv.org/html/2412.06464v3), arXiv2412.06464 | Gated decay plus selective delta updates; hybrids with sliding-window attention. Direct prior art for controlled memory and hybrid attention. |
| Zoology — Arora et al. | [arXiv2312.04927 full text](https://arxiv.org/pdf/2312.04927), [author code](https://github.com/HazyResearch/zoology) | Multi-query associative recall and gaps between easy synthetic recall and language. Our final single-query task is weaker and cannot support language-model claims. Consulted version is an arXiv manuscript, not a verified venue reproduction. |

Full text consulted for Titans introduction, Gated DeltaNet §§2–3.4 and Zoology
introduction/task distinction; Mamba-2 publisher metadata/abstract consulted.
No performance ratio from these works is assigned to our implementation. Current
paper pages show no correction notice in the consulted material; no exhaustive
errata check performed. More recent preprints appeared in the search; none was
used to claim novelty. Already-established overlap suffices to reject the broad
claim that combining attention, recurrence and gating is a new architecture.

The narrower potential research contribution would require a specific new
update/routing rule, strong independently trained controls, resource-accounted
results and new evidence. This laboratory supplies the test instrument first.
