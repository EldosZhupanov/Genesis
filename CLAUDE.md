# CLAUDE.md — adapter for Claude Code

**Canonical instructions: [`AGENTS.md`](AGENTS.md).** Read it first; it governs. This file only adds Claude-Code-specific operating notes and must not restate or contradict rules.

1. Onboard: read `AGENTS.md` → `.agents/CURRENT_STATE.md` → `.agents/HANDOFF.md` → `.agents/TASKS.md`. Quick digest: `python3 tools/agent_context.py`.
2. Run `git status --short` before editing. Untracked files under `results/foundation_model_precision_audit_001/` and `tools/fetch_precision_*.py` belong to an earlier unfinished study: leave them alone.
3. Use plan-then-edit for anything touching more than three files. Stage explicit paths only.
4. Tests: `python3 tools/run_cpu_ci.py`. Never run GPU, training or network-fetching scripts (see `AGENTS.md` §5.6).
5. Subagents/roles: role files in `.agents/roles/` are instructions only and grant no permissions.
6. Finish with an update to `.agents/HANDOFF.md` and a report that separates verified facts from unverified ones.
