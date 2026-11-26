# Artifact Storage & Large-File Policy

## 1. Classification of Repository Artifacts

| Tier | Description | Current Size / Max Blob | Storage Location | Git / Sharing Rule |
|---|---|---|---|---|
| **Tier 1 (Frozen Code & Historical Evidence)** | `genesis_lab/`, `src/`, `experiments/`, committed `results/` (incl. existing `.pt` checkpoints <= 12.63 MiB), `research/` reports/manifests | 1,874 tracked files; max blob `12.63 MiB` (`results/EXP-003/learning_001/*.pt`); `.git` total `164 MiB` | Tracked in Git | **Immutable.** All historical blobs remain in Git history and `main` (well below GitHub's 50 MiB warning and 100 MiB hard block limits). |
| **Tier 2 (Governed Root Files)** | `AGENTS.md`, `README.md`, `.gitignore` | < 20 KiB each | Tracked in Git | Pre-change hashes & exact freeze-commit history preserved (`ADR-004`). |
| **Tier 3 (Uncommitted In-Flight Work)** | 140 untracked files from `FOUNDATION-MODEL-PRECISION-UPSTREAM-001` (`results/foundation_model_precision_audit_001/` incl. `41.71 MiB` `operation_witness.pt`, downloaded third-party HTML/code) | `66.22 MiB` | Local disk + external backup `/home/eldos/genesis_lab_backups/pre_init_2026-11-26_f332d74/untracked/` | **Never commit or push** until independently reviewed and disposition decided by Owner (`GEN-003`). |
| **External System Artifacts** | `.venv/` (`4.6 GiB`), Triton CUBIN/PTX/LLIR caches, external authorization JSONs | Multi-GiB outside repo | `/home/eldos/.cache/genesis/` and `.venv/` | Never track in Git; verify via external SHA256 manifests only. |

## 2. Policy for Future Large Artifacts (Checkpoints, Witness Tensors, Datasets)

1. **Git size guardrails:** Do **not** commit binary checkpoints, serialized `.pt` witnesses, raw datasets, wheels (`.whl`), or compiled GPU kernels (`.cubin`, `.ptx`, `.so`) larger than **10 MiB** directly to normal Git history.
2. **Large-file protocol (> 10 MiB):**
   - Store the artifact locally under a run-scoped directory or external artifact store **only with SHA256 manifest registration** committed to Git (`RAW_SHA256.json` / `ARTIFACT_SHA256.json`).
   - Record exact deterministic generation/reproduction instructions and seed/commit provenance.
   - **Git LFS or cloud object storage:** Do **not** enable Git LFS tracking rules or paid external cloud buckets without explicit Owner authorization (`GEN-010`).
3. **Never delete historical checkpoints silently:** Existing tracked `.pt` checkpoints from `GL0`, `EXP-001`, `EXP-002`, `EXP-003`, and `FOUNDATION-*` remain intact in Git for full scientific provenance.
4. **Never add `results/` or `experiments/` to `.gitignore`:** Doing so would obscure unreviewed outputs or hide evidence provenance. Keep only secrets, virtualenvs, editor temps, and compiled caches in `.gitignore`.
