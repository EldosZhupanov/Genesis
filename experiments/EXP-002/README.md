# EXP-002 — Transformer baseline learning qualification

[Protocol](PROTOCOL.md), [config](config.json), [diagnosis](../../research/baseline_learning_diagnosis.md).
Core: src/genesis/baseline_tasks.py and baseline_learning.py, reusing unchanged
EXP-001 MemoryLM/Transformer. No hybrid training.

Run from repo root with .venv/bin/python experiments/EXP-002/run.py.
Phases: prepare, tiny, calibrate, train-final, evaluate; --out supplies a fresh
campaign path (results/EXP-002/run001); --device cuda or cpu. Phase outputs refuse
overwrite. Source/config and development data must be committed before training.
Commit selection before train-final and final weights before evaluate. Run only
the bounded phases authorized in PROTOCOL; no automatic retries or new seeds.

Unit tests: .venv/bin/python -m pytest -q. Commands/timing/limits, actual results
and later corrections will be recorded with unique immutable phase artifacts.
