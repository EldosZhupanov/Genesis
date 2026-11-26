# Security & Artifact Hygiene Audit — 2026-11-26

- **Scope:** Full working tree (1,877 tracked files + 140 untracked files before governance edits) and entire 74-commit Git history (`828b3d3..f332d74`) of `/home/eldos/genesis_lab`.
- **Execution method:** Read-only Python regex scans, `git rev-list` / `git cat-file` blob-size scan, and directory hygiene inspection. No secret values were printed or logged.

## 1. Summary Findings

| Check | Result | Details |
|---|---|---|
| `.env` / private key files in repo | **0 found** | Checked entire working tree excluding `.git/`, `.venv/`, `__pycache__/`, `.pytest_cache/` |
| API tokens / keys in tracked files | **0 found** | Scanned for GitHub (`ghp_/gho_/github_pat_`), Hugging Face (`hf_`), OpenAI (`sk-`), Anthropic (`sk-ant-`), Google (`AIza`), AWS (`AKIA/ASIA`), Slack (`xox*`), PEM headers, DB URIs, hardcoded secret assignments |
| API tokens / keys in 74-commit Git history | **0 found** | Scanned `git log --all -p` (excluding binary `.pt`/`.gz`) |
| `.whl` / `.so` / `.cubin` / `.ptx` binaries in working tree | **0 found** | External Triton caches live outside repo under `/home/eldos/.cache/genesis/` |
| Largest Git blob in history | **12.63 MiB** | `results/EXP-003/learning_001/{arm_0,arm_1,qualification}.pt` (28 blobs >= 2 MiB total; all well under GitHub 50 MiB warning / 100 MiB limit) |
| Total `.git` pack/object size | **164 MiB** | Safe for private GitHub repository push without Git LFS |

## 2. Local Metadata & Path Disclosures (Documented, Not Rewritten)

Because the repository preserves an immutable 74-commit research audit trail:
1. **Git commit author metadata:** Historical commits record `Eldos <a1a1guknara@gmail.com>` and `GENESIS Research Agent <genesis-agent@localhost>`. History was **not** rewritten, per project preservation rules.
2. **Local filesystem paths in frozen manifests/reports:** ~195 files reference `/home/eldos/...` (local cache/venv paths) and ~62 files reference `/root/...` (independent reviewer container labels such as `/root/model004_independent_review`). These contain no secrets or credentials and belong to immutable `SOURCE_SHA256` / `PRE_RUN_REVIEW` records.
3. **E-mail regex hits in tracked text files:** Only synthetic string tokens/method chains (`example.invalid`, `k.transpose`, `kc.transpose`) matched generic e-mail regexes in code/tests; zero personal e-mails appear in tracked source/docs outside Git commit headers.

## 3. Uncommitted Workspace Exclusion (`66.22 MiB`)

The 140 untracked files in `results/foundation_model_precision_audit_001/` and `tools/fetch_precision_*.py` contain:
- A `41.71 MiB` witness tensor (`operation_witness.pt`) + ten `1.7–1.8 MiB` exploratory tensors (`58.82 MiB` `.pt` total).
- Third-party downloaded arXiv HTML (`2610.38578v1.html`, `2611.03094v1.html`, etc.) and GitHub source snapshots (`transformers`, `OLMo-core`, `flash-linear-attention`, etc.).

**Action taken:** Backed up cleanly outside the repository (`/home/eldos/genesis_lab_backups/pre_init_2026-11-26_f332d74/untracked/`), left untouched on disk, and **strictly excluded from staging, commits, and GitHub push** pending Owner/agent review (`GEN-003`).

## 4. Hardening Applied

- Updated [`.gitignore`](../../.gitignore) (keeping all 5 original lines verbatim) to block accidental staging of `.env*`, private keys, editor backups, OS files, and lint/type caches without ignoring historical `results/` or `experiments/`.
- Added automated secret-pattern scanning to [`tools/verify_project_context.py`](../../tools/verify_project_context.py).
- Configured GitHub Actions CI ([`.github/workflows/ci.yml`](../../.github/workflows/ci.yml)) with minimal `contents: read` permissions, zero secrets, CPU-only wheels, and private repository visibility (`EldosZhupanov/Genesis`).
