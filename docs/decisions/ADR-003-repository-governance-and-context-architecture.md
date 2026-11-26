# ADR-003: Repository Governance, Logical Layout Preservation, and Universal Agent Context

- **Date:** 2026-11-26
- **Status:** ACCEPTED
- **Supersedes:** None (extends `DEC-001` and `DEC-002`)

## Context

`/home/eldos/genesis_lab` accumulated 74 commits across 21 branches, 1,877 tracked files, multiple experiment generations (`GL0`, `EXP-001..003`, `FOUNDATION-*`), and 19 `results/` directories. Many Python scripts (`tools/*.py`, `experiments/*/audit*.py`, `genesis_lab/analyze.py`) compute the repository root using `Path(__file__).resolve().parents[1..3]`, hardcode relative import paths (`sys.path.insert(0, str(ROOT / "src"))`), run `git rev-parse HEAD` provenance checks, and verify historical `SOURCE_SHA256.json` and `PRESERVED_FILES.json` manifests by exact relative path. Meanwhile, `README.md` (dated 2026-11-17) was severely stale relative to `HEAD` (`f332d74`), live context was scattered across stacked status headers in `NOW.md` and `GENESIS_STATUS.md`, and no remote GitHub repository or standardized AI-agent onboarding system existed.

## Alternatives Considered

1. **Physical reorganization:** Move `genesis_lab/`, `tools/`, `experiments/`, and `research/` into a fresh `src/`/`benchmarks/`/`artifacts/` hierarchy.
   - *Rejected:* Breaks `Path.parents` root resolution, Python module imports (`genesis_lab.*`, `tools.*`), 346 working local Markdown links, and over a thousand relative path entries in frozen `PRESERVED_FILES.json` / `SOURCE_SHA256.json` / `RAW_SHA256.json` manifests.
2. **Logical overlay + additive governance (Chosen):** Preserve all existing scientific directories and paths verbatim; map them clearly via [`docs/architecture/REPOSITORY_MAP.md`](../architecture/REPOSITORY_MAP.md); place universal agent context in `.agents/`, canonical instructions in [`AGENTS.md`](../../AGENTS.md), and thin tool adapters in [`CLAUDE.md`](../../CLAUDE.md) and [`GEMINI.md`](../../GEMINI.md); add registries without overwriting historical files.

## Decision

1. **Preserve physical layout:** Zero moves or renames of existing scientific source files, experiments, results, configs, or legacy `decisions/`. Avoid creating empty placeholder directories (`benchmarks/`, `artifacts/`).
2. **Preserve distinct model generations separately:** Keep `genesis_lab/models.py` (GL0), `src/genesis/exp001_models.py`, `src/genesis/memory_models.py`, `src/genesis/foundation.py`, and `src/genesis/foundation_model004.py` separate without merging by similarity.
3. **Single canonical instruction source:** [`AGENTS.md`](../../AGENTS.md) integrates full project governance while preserving all 28 original rules from 2026-11-16 verbatim. [`CLAUDE.md`](../../CLAUDE.md) and [`GEMINI.md`](../../GEMINI.md) delegate strictly to `AGENTS.md`.
4. **Single live state pointer:** `.agents/CURRENT_STATE.md` holds live state; `NOW.md` and `GENESIS_STATUS.md` remain frozen historical records through `f332d74`.
5. **Instruction-only roles:** `.agents/roles/` documents 10 specialized roles explicitly disclaimed as non-autonomous instructions that confer no additional execution rights.

## Risks & Limitations

- Future agents who skip `AGENTS.md` and read only `NOW.md` or `GENESIS_STATUS.md` could miss post-`f332d74` governance updates; mitigated by updating `README.md`, adding `CLAUDE.md`/`GEMINI.md`, and providing `python3 tools/agent_context.py`.
- Two frozen historical documents (`research/hypotheses/HYP-001-gated-delta-hybrid.md`, `research/sources/VERIFICATION_REGISTRY.md`) contain superseded labels (`audit_001.md`); keeping them frozen preserves provenance, while `research/hypotheses/REGISTRY.md` and `research/SCIENTIFIC_CLAIMS_REGISTRY.md` expose the authoritative current status.

## Evidence

- Physical inventory & manifest verification: [`../audit/INITIAL_REPOSITORY_AUDIT.md`](../audit/INITIAL_REPOSITORY_AUDIT.md)
- Logical-to-physical map: [`../architecture/REPOSITORY_MAP.md`](../architecture/REPOSITORY_MAP.md)
- Automated checker: [`../../tools/verify_project_context.py`](../../tools/verify_project_context.py)
