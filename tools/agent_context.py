"""Generate compact onboarding context dynamically from canonical GENESIS files.

Stdlib-only. Read-only. Does not replace reading AGENTS.md, CURRENT_STATE.md,
HANDOFF.md, and TASKS.md, and does not fabricate status.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git_out(*args: str) -> str:
    res = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return res.stdout.strip() if res.returncode == 0 else "UNKNOWN"


def extract_current_state(text: str) -> dict[str, object]:
    meta: dict[str, str] = {}
    for m in re.finditer(r"^\|\s*([^|\n]+?)\s*\|\s*([^|\n]+?)\s*\|$", text, re.M):
        k, v = m.group(1).strip(), m.group(2).strip()
        if k not in ("Field", "---"):
            meta[k] = v
    blockers = re.findall(r"(?m)^\d+\.\s+(.+)$", _section(text, "Blocking problems for Gate004 execution"))
    permitted = re.findall(r"(?m)^-\s+(.+)$", _section(text, "Permitted next actions"))
    return {"metadata": meta, "blockers": blockers, "permitted_actions": permitted}


def _section(text: str, heading_prefix: str) -> str:
    m = re.search(rf"(?ms)^##\s+{re.escape(heading_prefix)}[^\n]*\n(.*?)(?=^##\s+|\Z)", text)
    return m.group(1) if m else ""


def extract_tasks(text: str) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    sections = re.split(r"(?m)^###\s+(GEN-\d{3})\s+—\s+([^\n]+)$", text)
    for i in range(1, len(sections), 3):
        tid, title, body = sections[i], sections[i + 1].strip(), sections[i + 2]
        m = re.search(r"Status:\s*([A-Z]+)", body) or re.search(r"—\s*(REJECTED|DEFERRED)\b", title)
        status = m.group(1) if m else "UNKNOWN"
        grouped.setdefault(status, []).append({"id": tid, "title": title})
    return grouped


def extract_handoff_reads(text: str) -> list[str]:
    sec = _section(text, "7. Required reading")
    return re.findall(r"(?m)^\d+\.\s+(.+)$", sec)


def build_context() -> dict[str, object]:
    cs_path = ROOT / ".agents/CURRENT_STATE.md"
    tk_path = ROOT / ".agents/TASKS.md"
    hf_path = ROOT / ".agents/HANDOFF.md"
    gm_path = ROOT / "experiments/FOUNDATION-MODEL-GATE004/EXECUTION_MANIFEST.json"

    for p in (cs_path, tk_path, hf_path, gm_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing canonical source: {p.relative_to(ROOT)}")

    cs = extract_current_state(cs_path.read_text(encoding="utf-8"))
    tasks = extract_tasks(tk_path.read_text(encoding="utf-8"))
    reads = extract_handoff_reads(hf_path.read_text(encoding="utf-8"))
    manifest = json.loads(gm_path.read_text(encoding="utf-8"))

    status_lines = git_out("status", "--porcelain=v1", "-uall").splitlines()
    untracked_precision = [
        l for l in status_lines
        if l.startswith("?? ") and ("foundation_model_precision_audit_001" in l or "fetch_precision_" in l)
    ]

    return {
        "project": "GENESIS",
        "git": {
            "branch": git_out("branch", "--show-current"),
            "head": git_out("rev-parse", "HEAD"),
            "head_short": git_out("rev-parse", "--short", "HEAD"),
            "dirty_total_lines": len(status_lines),
            "untracked_precision_audit_lines": len(untracked_precision),
        },
        "gate004_manifest": {
            "status": manifest.get("status"),
            "pre_run_status": manifest.get("pre_run_status"),
            "execution_ready": manifest.get("execution_ready"),
            "execution_authorized": manifest.get("execution_authorized"),
        },
        "current_state": cs,
        "tasks_by_status": tasks,
        "required_reading": reads,
        "canonical_entry": ["AGENTS.md", ".agents/CURRENT_STATE.md", ".agents/HANDOFF.md", ".agents/TASKS.md"],
    }


def render_text(ctx: dict[str, object]) -> str:
    g = ctx["git"]
    m = ctx["gate004_manifest"]
    cs = ctx["current_state"]
    tasks = ctx["tasks_by_status"]
    lines = [
        "=== GENESIS AGENT ONBOARDING DIGEST (from canonical files) ===",
        f"Git: branch={g['branch']} head={g['head_short']} dirty_lines={g['dirty_total_lines']} (untracked_precision_audit={g['untracked_precision_audit_lines']})",
        f"Gate004: status={m['status']} pre_run={m['pre_run_status']} execution_ready={m['execution_ready']} authorized={m['execution_authorized']}",
        f"Phase: {cs['metadata'].get('Research phase', 'UNKNOWN')}",
        f"Last GPU campaign (consumed): {cs['metadata'].get('Last completed GPU experiment', 'UNKNOWN')}",
        "",
        "Tasks:",
    ]
    for st in ("ACTIVE", "BLOCKED", "PROPOSED", "COMPLETED", "REJECTED", "DEFERRED"):
        items = tasks.get(st, [])
        if items:
            summary = ", ".join(f"{t['id']} ({t['title']})" for t in items)
            lines.append(f"  [{st}] {summary}")
    lines.append("")
    lines.append("Gate004 Blockers:")
    for b in cs["blockers"]:
        lines.append(f"  - {b}")
    lines.append("")
    lines.append("Mandatory Read Order: " + " -> ".join(ctx["canonical_entry"]))
    lines.append("Run `python3 tools/verify_project_context.py` and `python3 tools/run_cpu_ci.py` for verification.")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Print live GENESIS onboarding digest.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    parser.add_argument("--check", action="store_true", help="Validate canonical parsing cleanly.")
    args = parser.parse_args()

    try:
        ctx = build_context()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.check:
        if not ctx["tasks_by_status"].get("ACTIVE") and not ctx["tasks_by_status"].get("BLOCKED"):
            print("ERROR: Expected active or blocked tasks in TASKS.md", file=sys.stderr)
            return 1
        print(json.dumps({"status": "OK", "git_head": ctx["git"]["head_short"], "gate004": ctx["gate004_manifest"]["status"]}))
        return 0

    if args.json:
        print(json.dumps(ctx, indent=2))
    else:
        print(render_text(ctx))
    return 0


if __name__ == "__main__":
    sys.exit(main())
