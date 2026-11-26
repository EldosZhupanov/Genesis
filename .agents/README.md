# `.agents/` — agent context for GENESIS

Everything a new AI agent needs to continue the work without chat history. Canonical rules live in [`../AGENTS.md`](../AGENTS.md); these files hold project knowledge and live state.

| File | Purpose | Who updates it |
|---|---|---|
| [`PROJECT_CONTEXT.md`](PROJECT_CONTEXT.md) | Stable background: history, mission, architectures, math, terminology, methodology, claims | Documentation role, rarely |
| [`CURRENT_STATE.md`](CURRENT_STATE.md) | **Only** live status: subsystem table, blockers, permitted/prohibited actions | Every agent that verifies a new fact |
| [`HANDOFF.md`](HANDOFF.md) | What the last agent did/did not do; what to read next | Every agent, after any substantial task |
| [`TASKS.md`](TASKS.md) | Task registry `GEN-NNN` | Orchestrator/any agent closing a task |
| [`WORKFLOW.md`](WORKFLOW.md) | 14-step lifecycle | Rarely |
| [`RESEARCH_RULES.md`](RESEARCH_RULES.md) | Scientific-integrity rules | Owner decision only |
| [`roles/`](roles/) | Ten role instruction files | Rarely |

Rules for this directory:
- No chat transcripts, no secrets, no copied third-party text.
- Every status line needs an evidence pointer (path and/or commit). Unknown = `UNKNOWN`/`NOT_RECORDED`/`NOT_TESTED`.
- `python3 tools/verify_project_context.py` validates required files, links, task IDs, hypothesis statuses and manifests. It never rewrites anything.
- Role files are *instructions for one agent adopting a role*. They do not implement an autonomous multi-agent runtime and add no permissions.
