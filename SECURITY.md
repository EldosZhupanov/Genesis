# Security & Data-Hygiene Policy

## 1. Repository Visibility & Access

- **Visibility:** `EldosZhupanov/Genesis` is **Private** by default because it contains unpublished experimental designs, internal audit logs, and research records.
- **No external services / credentials:** All project tooling operates offline on local files. CI runs strictly CPU-only with `permissions: contents: read` and zero repository secrets.

## 2. Forbidden Commits

Never commit or push:
- API keys, GitHub tokens (`ghp_*`, `gho_*`, `github_pat_*`), Hugging Face tokens (`hf_*`), cloud access keys, bearer tokens, `.env` files, SSH/TLS private keys (`.pem`, `.key`, `.p12`, `.pfx`).
- Untrusted/unreviewed downloaded datasets or large binary caches (`.venv/`, Triton `.cubin`/`.llir`/`.ptx`, `.whl` archives).
- Personally identifiable data not already part of immutable Git commit metadata.

## 3. Automated Checks

- [`tools/verify_project_context.py`](tools/verify_project_context.py) scans tracked non-binary files for secret patterns on every run and in GitHub Actions CI.
- Any secret discovered in working tree or Git history **immediately blocks push/publication**. Do not print secret values in logs or reports; stop and escalate to the repository Owner before taking remediation action (never rewrite Git history autonomously).

## 4. Reporting Security Issues

Since this is a private single-owner research repository without a public security mailbox, report any discovered credential leak, dependency risk, or workspace exposure directly to the repository Owner (`EldosZhupanov`) via private channel and record only sanitized metadata (path + pattern name, never values) in `docs/audit/`.
