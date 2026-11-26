# ADR-004: Artifact Storage Tiers, GitHub Migration, and Manifest Provenance Continuity

- **Date:** 2026-11-26
- **Status:** ACCEPTED
- **Related:** `DEC-001`, [`ADR-003`](ADR-003-repository-governance-and-context-architecture.md), [`../engineering/ARTIFACT_STORAGE_POLICY.md`](../engineering/ARTIFACT_STORAGE_POLICY.md)

## Context

Prior GENESIS gates generated 1,877 tracked files (~204.7 MiB, max single blob 12.63 MiB) and multiple cumulative SHA256 manifests (`PRESERVED_FILES.json`, `SOURCE_SHA256.json`, `HISTORICAL_SHA256.json`). Notably, historical manifests from `EXP-003`, `FP32-BACKWARD-005`, `BF16-001`, and `FOUNDATION-MODEL-GATE004` included root governance/documentation files (`AGENTS.md`, `README.md`, `.gitignore`, `NOW.md`, `GENESIS_STATUS.md`, `research/research_log.md`) alongside immutable scientific code and raw outputs. Additionally, 140 untracked files (66.22 MiB, including a 41.71 MiB `operation_witness.pt`) from an unreviewed, incomplete CPU precision diagnostic (`FOUNDATION-MODEL-PRECISION-UPSTREAM-001`) sit in the local working tree.

## Alternatives Considered

1. **Freeze `AGENTS.md`, `README.md`, and `.gitignore` completely (create separate governance filenames instead):**
   - *Rejected:* Directly conflicts with Phase 4, Phase 9, and Phase 10 requirements for canonical root `AGENTS.md`, world-class root `README.md`, and hardened `.gitignore`.
2. **Re-hash historical manifests to match updated `AGENTS.md`, `README.md`, `.gitignore`:**
   - *Rejected:* Violates immutable historical evidence rules (`RESEARCH_RULES.md` §3).
3. **Tiered Provenance + Clean GitHub Migration (Chosen):**
   - **Tier 1 (Immutable Scientific Assets):** All `src/`, `genesis_lab/`, `experiments/`, `results/`, `architectures/`, `configs/`, `decisions/`, `tests/`, prior `tools/`, prior `research/`, `pyproject.toml`, `requirements-lock.txt`, `.gitattributes`, `NOW.md`, `GENESIS_STATUS.md` remain 100% byte-identical at `HEAD`.
   - **Tier 2 (Owner-Authorized Root Governance Updates):** Only `AGENTS.md`, `README.md`, and `.gitignore` are updated. Pre-change SHA256s are recorded in [`../audit/PROTECTED_FILES_INVENTORY.json`](../audit/PROTECTED_FILES_INVENTORY.json), exact pre-change `README.md` is archived in [`../audit/LEGACY_README_2026-11-17.md`](../audit/LEGACY_README_2026-11-17.md), original 28 rules of `AGENTS.md` are retained verbatim inside `AGENTS.md`, and [`../../tools/verify_project_context.py`](../../tools/verify_project_context.py) verifies Tier-1 hashes on disk while verifying Tier-2 historical manifest hashes against their exact Git freeze commits (`5b86069`, `2a752c8`, `c193728`).
   - **Tier 3 (Uncommitted In-Flight Diagnostic Workspace):** All 140 untracked files are backed up externally with SHA256 verification (`/home/eldos/genesis_lab_backups/pre_init_2026-11-26_f332d74/untracked/`) and left untouched on disk, **never staged or pushed** until reviewed (`GEN-003`).
   - **Git History & Large Files:** Preserve all 74 existing linear commits and 20 `research/*` branches intact without rewriting history; fast-forward `main` cleanly to `f332d74` before governance commits; push to private `EldosZhupanov/Genesis` (all tracked blobs ≤ 12.63 MiB, below GitHub 50/100 MiB thresholds; no LFS or paid storage activated).

## Risks & Limitations

- Historical verification scripts from earlier branches (e.g., `audit_foundation_fp32_backward005_result.py`) check `AGENTS.md` in `SOURCE_SHA256.json` on the working tree and therefore will report a mismatch on `AGENTS.md` if run from the post-governance `main` HEAD rather than from their frozen source commit (`5b86069` / `32c84ac`). Running them from their freeze commit or checking Tier-1 vs Tier-2 in `verify_project_context.py` resolves ambiguity without altering history.
- Future artifacts exceeding 10 MiB require an explicit storage/LFS decision (`GEN-010`).

## Evidence

- Pre-change protected inventory: [`../audit/PROTECTED_FILES_INVENTORY.json`](../audit/PROTECTED_FILES_INVENTORY.json)
- Legacy README archive: [`../audit/LEGACY_README_2026-11-17.md`](../audit/LEGACY_README_2026-11-17.md)
- Storage policy: [`../engineering/ARTIFACT_STORAGE_POLICY.md`](../engineering/ARTIFACT_STORAGE_POLICY.md)
