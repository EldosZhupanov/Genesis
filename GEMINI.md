# GEMINI.md — adapter for Gemini CLI / Antigravity

**Canonical instructions: [`AGENTS.md`](AGENTS.md).** Read it first; it governs. This file only adds Gemini/Antigravity-specific notes and must not restate or contradict rules.

1. Onboard: read `AGENTS.md` → `.agents/CURRENT_STATE.md` → `.agents/HANDOFF.md` → `.agents/TASKS.md`. Quick digest: `python3 tools/agent_context.py`.
2. Before any tool call that writes, run `git status --short`; preserve unrelated untracked files (earlier unfinished precision study, see `.agents/HANDOFF.md`).
3. Prefer targeted search (`rg`) over reading large directories; never recurse into `.venv/`, `.git/`, raw `results/` payloads (`.pt`, caches).
4. Tests: `python3 tools/run_cpu_ci.py`. No GPU/CUDA/training/download runs without the explicit authorization described in `AGENTS.md` §5.6.
5. Subagent roles (`.agents/roles/`) are instructions only and add no permissions.
6. Finish with an update to `.agents/HANDOFF.md` and a report that separates verified facts from unverified ones.
