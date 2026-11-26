# Agent workflow (standard lifecycle)

Follow the steps in order; skipping a step requires a written reason in `HANDOFF.md`.

1. **Read `AGENTS.md`.** Rules, forbidden actions, compute permission.
2. **Read `.agents/CURRENT_STATE.md`.** Live status, blockers, permitted/prohibited actions.
3. **Read `.agents/HANDOFF.md`.** What the previous agent left open; required reading list.
4. **Check Git.** `git status --short`, `git log -3 --oneline`, `git branch --show-current`. Note unrelated untracked files and leave them alone.
5. **Define task boundaries.** Pick a `GEN-NNN` from `TASKS.md` (or propose one). Write what is in scope, out of scope, and which frozen paths must not change. If the task needs compute authorization, stop and ask the owner (`AGENTS.md` §5.6).
6. **Study the relevant science.** Find the experiment via `research/EXPERIMENTS_REGISTRY.md`; read its protocol, result, and raw-evidence README; check `research/SCIENTIFIC_CLAIMS_REGISTRY.md` for what is already falsified so it is not repeated.
7. **Plan.** Atomic steps, edit order, checks, do-not-touch list. More than three files or any architectural change: show the plan first.
8. **Implement.** Smallest patch; new files for new work; frozen files untouched.
9. **Run allowed checks.** CPU-only (`python3 tools/run_cpu_ci.py`, targeted tests). Report exact counts; do not run CUDA/optimizer/network tests.
10. **Check reproducibility.** Seeds, config, source SHA, hashes recorded; `python3 tools/verify_project_context.py` passes; no frozen hash changed.
11. **Update documentation.** Registries, reports, `CURRENT_STATE.md` (verified facts only).
12. **Update `TASKS.md` and `HANDOFF.md`.** Status, evidence, risks, next reads, items needing owner authorization.
13. **Commit.** Explicit paths, `<area>: <imperative>` message, one logical step per commit, tree green. Push only what the task allows.
14. **Report.** Changed paths, checks run with results, checks not run, open risks, next permitted task. Label self-review as self-review.
