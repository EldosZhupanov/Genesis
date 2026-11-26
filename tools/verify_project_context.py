"""Read-only repository governance, link, registry, manifest, and secret verifier.

Stdlib-only. Never modifies any repository file or runs CUDA/training code.
Returns non-zero exit code on any integrity violation.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_FILES = [
    "AGENTS.md",
    "CLAUDE.md",
    "GEMINI.md",
    "README.md",
    "README.ru.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "CHANGELOG.md",
    ".gitignore",
    ".gitattributes",
    "pyproject.toml",
    "requirements-lock.txt",
    ".agents/README.md",
    ".agents/PROJECT_CONTEXT.md",
    ".agents/CURRENT_STATE.md",
    ".agents/HANDOFF.md",
    ".agents/TASKS.md",
    ".agents/WORKFLOW.md",
    ".agents/RESEARCH_RULES.md",
    ".agents/roles/ORCHESTRATOR.md",
    ".agents/roles/AI_SCIENTIST.md",
    ".agents/roles/ML_ENGINEER.md",
    ".agents/roles/MATHEMATICAL_AUDITOR.md",
    ".agents/roles/EXPERIMENT_ENGINEER.md",
    ".agents/roles/REPRODUCIBILITY_AUDITOR.md",
    ".agents/roles/PERFORMANCE_ENGINEER.md",
    ".agents/roles/SECURITY_AUDITOR.md",
    ".agents/roles/DOCUMENTATION_ENGINEER.md",
    ".agents/roles/CRITICAL_REVIEWER.md",
    "docs/audit/INITIAL_REPOSITORY_AUDIT.md",
    "docs/audit/LEGACY_README_2026-11-17.md",
    "docs/audit/PROTECTED_FILES_INVENTORY.json",
    "docs/audit/SECURITY_AUDIT_2026-11-26.md",
    "docs/architecture/REPOSITORY_MAP.md",
    "docs/decisions/README.md",
    "docs/decisions/ADR-003-repository-governance-and-context-architecture.md",
    "docs/decisions/ADR-004-artifact-storage-and-manifest-provenance.md",
    "docs/engineering/ENVIRONMENT_AND_REPRODUCIBILITY.md",
    "docs/engineering/ARTIFACT_STORAGE_POLICY.md",
    "docs/onboarding/AI_AGENT_ONBOARDING.md",
    "docs/research/FOUNDATION_GATE004_BLOCKERS.md",
    "research/RESEARCH_LOG_INDEX.md",
    "research/EXPERIMENTS_REGISTRY.md",
    "research/SCIENTIFIC_CLAIMS_REGISTRY.md",
    "research/hypotheses/REGISTRY.md",
    "research/research_log.md",
    "research/hypotheses/HYP-001-gated-delta-hybrid.md",
    "research/sources/VERIFICATION_REGISTRY.md",
    "tools/verify_project_context.py",
    "tools/agent_context.py",
    "tools/run_cpu_ci.py",
    ".github/workflows/ci.yml",
    ".github/pull_request_template.md",
    ".github/ISSUE_TEMPLATE/hypothesis.yml",
    ".github/ISSUE_TEMPLATE/experiment.yml",
    ".github/ISSUE_TEMPLATE/bug_report.yml",
    ".github/ISSUE_TEMPLATE/config.yml",
]

ALLOWED_HYPOTHESIS_STATUSES = {
    "PROPOSED",
    "PREREGISTERED",
    "UNDER_INVESTIGATION",
    "SUPPORTED_WITHIN_SCOPE",
    "FALSIFIED",
    "INCONCLUSIVE",
    "DEFERRED",
}

ALLOWED_TASK_STATUSES = {
    "COMPLETED",
    "ACTIVE",
    "BLOCKED",
    "PROPOSED",
    "REJECTED",
    "DEFERRED",
}

TIER2_GOVERNANCE_ROOT = {"AGENTS.md", "README.md", ".gitignore"}

SECRET_PATTERNS = {
    "github_token": re.compile(r"\b(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    "github_pat": re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    "hf_token": re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    "openai_key": re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
    "anthropic_key": re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"),
    "google_api_key": re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b"),
    "aws_key": re.compile(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b"),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----"),
    "db_uri_creds": re.compile(r"(?:postgres|mysql|mongodb|redis)://[^/\s:@]+:[^/\s@]+@", re.I),
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def strip_code_from_markdown(text: str) -> str:
    lines = []
    in_fence = False
    fence_char = ""
    for line in text.splitlines():
        stripped = line.lstrip()
        if not in_fence and (stripped.startswith("```") or stripped.startswith("~~~")):
            in_fence = True
            fence_char = stripped[:3]
            continue
        if in_fence:
            if stripped.startswith(fence_char):
                in_fence = False
            continue
        # Remove inline backtick spans
        cleaned = re.sub(r"`[^`]*`", "", line)
        lines.append(cleaned)
    return "\n".join(lines)


def check_required_files(errors: list[str]) -> None:
    for rel in REQUIRED_FILES:
        p = ROOT / rel
        if not p.is_file():
            errors.append(f"Missing required file: {rel}")
        elif p.stat().st_size == 0:
            errors.append(f"Required file is empty: {rel}")


def check_markdown_links(errors: list[str]) -> int:
    link_re = re.compile(r"(?<!!)\[[^\]]*\]\(([^)]+)\)")
    checked = 0
    for md in sorted(ROOT.rglob("*.md")):
        rel_parts = md.relative_to(ROOT).parts
        if any(x in rel_parts for x in (".git", ".venv", ".pytest_cache", "upstream")):
            continue
        if len(rel_parts) >= 2 and rel_parts[0] == "results" and rel_parts[1] == "foundation_model_precision_audit_001":
            continue
        if md.relative_to(ROOT).as_posix() == "docs/audit/LEGACY_README_2026-11-17.md":
            continue  # verbatim byte archive of old root README; verified via SHA256 instead
        cleaned = strip_code_from_markdown(md.read_text(encoding="utf-8", errors="ignore"))
        for m in link_re.finditer(cleaned):
            raw_target = m.group(1).strip()
            if not raw_target or raw_target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target = raw_target.split()[0].strip("<>")
            path_part = target.split("#", 1)[0]
            if not path_part:
                continue
            checked += 1
            resolved = (md.parent / path_part).resolve()
            try:
                resolved.relative_to(ROOT.resolve())
            except ValueError:
                errors.append(f"Markdown link escapes repository root in {md.relative_to(ROOT)}: {raw_target}")
                continue
            if not resolved.exists():
                errors.append(f"Broken markdown link in {md.relative_to(ROOT)}: {raw_target}")
    return checked


def check_research_status_consistency(errors: list[str]) -> None:
    manifest_path = ROOT / "experiments/FOUNDATION-MODEL-GATE004/EXECUTION_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "GO_DESIGN_ONLY" or manifest.get("pre_run_status") != "NO-GO_PRE_RUN":
        errors.append("Gate004 EXECUTION_MANIFEST.json status altered unexpectedly.")
    if manifest.get("execution_ready") is not False or manifest.get("execution_authorized") is not False:
        errors.append("Gate004 EXECUTION_MANIFEST.json execution flags must remain false.")

    required_status_docs = [
        ".agents/CURRENT_STATE.md",
        ".agents/HANDOFF.md",
        "docs/research/FOUNDATION_GATE004_BLOCKERS.md",
        "README.md",
    ]
    for rel in required_status_docs:
        p = ROOT / rel
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        if "GO_DESIGN_ONLY" not in txt or "NO-GO_PRE_RUN" not in txt:
            errors.append(f"Status document {rel} missing GO_DESIGN_ONLY / NO-GO_PRE_RUN Gate004 status.")
        if "FOUNDATION-MODEL-PRECISION-UPSTREAM-001" not in txt:
            errors.append(f"Status document {rel} missing FOUNDATION-MODEL-PRECISION-UPSTREAM-001 reference.")
        if re.search(r"Gate004\s*(?:status|is|:|=)\s*(?:PASS|AUTHORIZED|EXECUTION_READY)", txt, re.I):
            errors.append(f"Contradictory Gate004 PASS/AUTHORIZED claim in {rel}")

    # Verify evidence paths referenced in CURRENT_STATE.md (excluding untracked precision workspace)
    cs_path = ROOT / ".agents/CURRENT_STATE.md"
    if cs_path.is_file():
        cs_txt = cs_path.read_text(encoding="utf-8")
        path_re = re.compile(
            r"`((?:experiments|results|research|docs|architectures|src|genesis_lab|tools)/[A-Za-z0-9_./-]+\.(?:md|json|csv|py|pt))`"
        )
        for m in path_re.finditer(cs_txt):
            rel = m.group(1)
            if rel.startswith("results/foundation_model_precision_audit_001/") or rel.startswith("tools/fetch_precision_"):
                continue
            if "*" in rel:
                continue
            if not (ROOT / rel).exists():
                errors.append(f"Evidence pointer in .agents/CURRENT_STATE.md missing on disk: {rel}")


def check_tasks_registry(errors: list[str]) -> int:
    p = ROOT / ".agents/TASKS.md"
    if not p.is_file():
        return 0
    txt = p.read_text(encoding="utf-8")
    sections = re.split(r"(?m)^###\s+(GEN-\d{3})\b", txt)
    ids: list[str] = []
    for i in range(1, len(sections), 2):
        tid = sections[i]
        body = sections[i + 1] if i + 1 < len(sections) else ""
        ids.append(tid)
        # Status can be in heading ("— REJECTED" / "— DEFERRED") or body ("- Status: COMPLETED")
        heading_line = body.splitlines()[0] if body.splitlines() else ""
        m = re.search(r"Status:\s*([A-Z]+)", body) or re.search(r"—\s*(REJECTED|DEFERRED)\b", heading_line)
        if not m:
            errors.append(f"Task {tid} in .agents/TASKS.md has no recognized Status.")
        elif m.group(1) not in ALLOWED_TASK_STATUSES:
            errors.append(f"Task {tid} has invalid status {m.group(1)}.")
    if len(ids) != len(set(ids)):
        dups = sorted({x for x in ids if ids.count(x) > 1})
        errors.append(f"Duplicate task IDs in .agents/TASKS.md: {dups}")
    if len(ids) < 10:
        errors.append(f"Expected at least 10 tasks in .agents/TASKS.md, found {len(ids)}")
    return len(ids)


def check_hypothesis_registry(errors: list[str]) -> int:
    p = ROOT / "research/hypotheses/REGISTRY.md"
    if not p.is_file():
        return 0
    txt = p.read_text(encoding="utf-8")
    statuses = re.findall(r"(?m)^-\s+\*\*Status:\*\*\s+([A-Z_]+)\b", txt)
    if not statuses:
        errors.append("No hypothesis statuses found in research/hypotheses/REGISTRY.md.")
        return 0
    for st in statuses:
        if st not in ALLOWED_HYPOTHESIS_STATUSES:
            errors.append(f"Invalid hypothesis status in research/hypotheses/REGISTRY.md: {st}")
    return len(statuses)


def verify_manifest_dict(
    label: str,
    mapping: dict[str, str],
    base_dir: Path,
    errors: list[str],
    skip_tier2: bool = False,
) -> int:
    checked = 0
    for rel, expected in mapping.items():
        if not isinstance(expected, str) or len(expected) != 64:
            continue
        if skip_tier2 and rel in TIER2_GOVERNANCE_ROOT:
            continue
        fp = base_dir / rel
        if not fp.is_file():
            errors.append(f"[{label}] Missing protected file: {rel}")
            continue
        actual = sha256_file(fp)
        if actual != expected:
            errors.append(f"[{label}] SHA256 mismatch for {rel}: expected {expected[:12]}, got {actual[:12]}")
        checked += 1
    return checked


def check_manifests(errors: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}

    # 1. Complete Tier-1 inventory created before governance edits
    inv_path = ROOT / "docs/audit/PROTECTED_FILES_INVENTORY.json"
    if inv_path.is_file():
        inv = json.loads(inv_path.read_text(encoding="utf-8"))
        counts["tier1_inventory"] = verify_manifest_dict(
            "PROTECTED_FILES_INVENTORY:tier1", inv.get("tier1_sha256", {}), ROOT, errors
        )
        # Verify Legacy README archive and AGENTS preserved suffix match pre-change hashes
        t2 = inv.get("tier2_pre_change_sha256", {})
        leg = ROOT / "docs/audit/LEGACY_README_2026-11-17.md"
        if leg.is_file() and "README.md" in t2:
            if sha256_file(leg) != t2["README.md"]:
                errors.append("docs/audit/LEGACY_README_2026-11-17.md does not match pre-change README.md SHA256.")
        if "AGENTS.md" in t2 and (ROOT / "AGENTS.md").is_file():
            ag_bytes = (ROOT / "AGENTS.md").read_bytes()
            # Check via git if original commit exists, or check preserved section marker
            if "Preserved Baseline Rules (original `AGENTS.md`" not in ag_bytes.decode("utf-8", errors="ignore"):
                errors.append("AGENTS.md missing Preserved Baseline Rules section.")

    # 2. Core frozen historical manifests (working tree for Tier-1; git history for Tier-2 if present)
    standard_manifests = [
        ("EXP-002/PROTECTED", "experiments/EXP-002/PROTECTED.json", "sha256", ROOT, False),
        ("EXP-003/PROTECTED", "experiments/EXP-003/PROTECTED.json", "sha256", ROOT, False),
        ("FP32-005/SOURCE", "experiments/FOUNDATION-FP32-BACKWARD-005/SOURCE_SHA256.json", "sha256", ROOT, True),
        ("FP32-005/RAW", "results/foundation_fp32_backward_005/run001/RAW_SHA256.json", "sha256", ROOT, False),
        ("BF16-001/SOURCE", "experiments/FOUNDATION-BF16-001/SOURCE_SHA256.json", "sha256", ROOT, True),
        ("BF16-001/RAW", "results/foundation_bf16_001/run001/RAW_SHA256.json", "sha256", ROOT, False),
        ("GATE004/SOURCE", "experiments/FOUNDATION-MODEL-GATE004/SOURCE_SHA256.json", "sha256", ROOT, True),
        ("GATE004/CPU_EVIDENCE", "experiments/FOUNDATION-MODEL-GATE004/CPU_EVIDENCE_SHA256.json", "sha256", ROOT, False),
        ("PRECISION-001/SOURCE", "research/experiments/FOUNDATION-MODEL-PRECISION-001/SOURCE_SHA256.json", "sha256", ROOT, False),
        ("GL0/hashes", "results/gl0_smoke/hashes.json", None, ROOT / "results/gl0_smoke", False),
    ]
    for label, mf_rel, key, base, skip_t2 in standard_manifests:
        mf = ROOT / mf_rel
        if not mf.is_file():
            errors.append(f"Missing manifest: {mf_rel}")
            continue
        data = json.loads(mf.read_text(encoding="utf-8"))
        mapping = data[key] if key else data
        counts[label] = verify_manifest_dict(label, mapping, base, errors, skip_tier2=skip_t2)

    # 3. Verify Tier-2 original bytes via git show at freeze commits when full history is present
    freeze_checks = [
        ("5b86069", "experiments/FOUNDATION-FP32-BACKWARD-005/SOURCE_SHA256.json", "AGENTS.md"),
        ("2a752c8", "experiments/FOUNDATION-BF16-001/SOURCE_SHA256.json", "AGENTS.md"),
        ("c193728", "experiments/FOUNDATION-MODEL-GATE004/SOURCE_SHA256.json", "AGENTS.md"),
        ("c193728", "experiments/FOUNDATION-MODEL-GATE004/HISTORICAL_SHA256.json", "README.md"),
        ("c193728", "experiments/FOUNDATION-MODEL-GATE004/HISTORICAL_SHA256.json", ".gitignore"),
    ]
    for commit, mf_rel, target_rel in freeze_checks:
        check_commit = subprocess.run(
            ["git", "cat-file", "-e", f"{commit}:{target_rel}"],
            cwd=ROOT, capture_output=True,
        )
        if check_commit.returncode != 0:
            continue  # shallow clone fallback
        blob = subprocess.check_output(["git", "show", f"{commit}:{target_rel}"], cwd=ROOT)
        expected = json.loads((ROOT / mf_rel).read_text(encoding="utf-8"))["sha256"][target_rel]
        if sha256_bytes(blob) != expected:
            errors.append(f"Git freeze commit {commit}:{target_rel} hash mismatch vs {mf_rel}")

    # 4. JSON parseability check on active configs/manifests
    for jrel in [
        "experiments/FOUNDATION-MODEL-GATE004/EXECUTION_MANIFEST.json",
        "research/experiments/FOUNDATION-MODEL-PRECISION-001/CONFIG.json",
    ]:
        try:
            json.loads((ROOT / jrel).read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Invalid JSON in {jrel}: {exc}")

    return counts


def check_secrets(errors: list[str]) -> int:
    scanned = 0
    # Scan all tracked files plus newly added governance/doc/tool/ci files
    tracked = set(subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines())
    candidates = set(tracked) | set(REQUIRED_FILES)
    for rel in sorted(candidates):
        p = ROOT / rel
        if not p.is_file() or p.suffix in (".pt", ".gz", ".bin", ".pyc"):
            continue
        scanned += 1
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat_name, rx in SECRET_PATTERNS.items():
            if rx.search(txt):
                errors.append(f"Potential secret ({pat_name}) detected in {rel} (value suppressed)")
    return scanned


def main() -> int:
    errors: list[str] = []
    check_required_files(errors)
    links_checked = check_markdown_links(errors)
    check_research_status_consistency(errors)
    tasks_checked = check_tasks_registry(errors)
    hyps_checked = check_hypothesis_registry(errors)
    manifest_counts = check_manifests(errors)
    files_secret_scanned = check_secrets(errors)

    summary = {
        "status": "PASS" if not errors else "FAIL",
        "required_files_checked": len(REQUIRED_FILES),
        "markdown_links_checked": links_checked,
        "tasks_checked": tasks_checked,
        "hypotheses_checked": hyps_checked,
        "manifest_counts": manifest_counts,
        "files_secret_scanned": files_secret_scanned,
        "error_count": len(errors),
        "errors": errors,
    }
    print(json.dumps(summary, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
