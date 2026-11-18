# Foundation engineering001 — reproducible negative gate

**NO-GO at CUDA intake; GPU performance NOT MEASURED.** The independent CPU
reference/model tests pass, but optimized execution was never reached. See
[full report](../../research/FOUNDATION_ENGINEERING_GATE_001.md).

## Artifact map and provenance

| Artifact | Meaning |
|---|---|
| `run001/` | immutable parse-time launcher failure at source511d570; raw commitd12af8d |
| `run002/` | immutable CUDA readiness failure at repaired sourcef93b7ce; raw commitf648e6e |
| `analysis001/ANALYSIS.json` | frozen analyzer on run002: zero rows/checks; internally consistent failed record |
| `analysis001/RAW_SHA256.json` | all15 raw files across both runs |
| `analysis001/HOST_OBSERVATION.json` | later read-only inventory; not the missing intake CUDA bytes |
| `analysis001/PRESERVATION.json` | all386 historical hashes unchanged |
| `analysis001/STATIC_ESTIMATES.json` | analytical counts/cache/logit payloads, not performance measurements |
| `analysis001/PLANNED_CELLS.csv` | all20 intended cells explicitly NOT_REACHED |
| `FINAL_REVIEW.json` | independent read-only final review |
| `EVIDENCE_MANIFEST.json` | explicit final file integrity boundary; not scientific validation |

Protocol/config and package review are in
[`experiments/FOUNDATION-ENGINEERING-001/`](../../experiments/FOUNDATION-ENGINEERING-001/PROTOCOL.md).
The parser-only amendment is prospective; memory/tolerance/model conditions did
not change. Source freeze and raw-results freeze are distinct commits. No push.

## CPU replay (no CUDA or optimization)

From `/home/eldos/genesis_lab`:

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q \
  -k 'not test_small_batch_can_be_fitted and not test_runner_persistence_timeout_and_no_overwrite and not cuda'
.venv/bin/python tools/analyze_foundation_gate.py results/foundation_engineering_001/run002
git diff --check
```

Observed regression110PASS,10deselected,30.36s before repaired freeze. Exclusions
are five old optimizer/training and five old CUDA tests; this is not an unrestricted
full-suite claim. Selected new CLI/model/watchdog/analysis suite24PASS,5.68s;
six entrypoints/modules py_compile passed. Pre-run review also independently ran
CLI/help and watchdog tests. CPU tests do not import FLA or initialize CUDA.

Raw-source verification can be done without execution by comparing each run's
`metadata.json/source_sha256` with `git show <git_commit>:<path>`. Protect old
artifacts using `experiments/FOUNDATION-ENGINEERING-001/PROTECTED.json`.

## Dependency replay (download/extract only)

```bash
.venv/bin/python tools/prepare_foundation_deps.py \
  --destination /tmp/genesis_gate_deps \
  --manifest experiments/FOUNDATION-ENGINEERING-001/DEPENDENCIES_INTAKE.json
```

This fetches only pinned official fla-core0.6.0 and einops0.8.2 pure-Python wheels,
checks SHA256/RECORD and extracts; no pip install,dependency resolution or import.
Both are MIT; installed torch/Triton licenses remain their own. The isolated
directory is deliberately not on ambient PYTHONPATH; only the watched worker
inserts it after intake. No weights or private data are required.

## Executed GPU command and replay boundary

At cleanf93b7ce, the executed command was:

```bash
.venv/bin/python tools/foundation_gate_watch.py \
  --output results/foundation_engineering_001/run002 \
  --deps /tmp/genesis_gate_deps --budget-s 599
```

The output directory already exists, so repeating this command refuses to
overwrite it. **Do not replay GPU now:** gate001 has stopped. A future replay
requires its own explicit budget/protocol and a new output path; the remaining
time in this campaign is not automatic retry authorization. The source remains
frozen and the known missing exact-memory logging has not been silently repaired.

The parent watchdog covers process startup,torch/CUDA initialization,imports,JIT
and all planned work, with independent SIGTERM/SIGKILL timers. Models run one at
a time; allocator cap4608MiB,free-memory requirement5120MiB. Warmup1,repeats3,
CUDA synchronization and telemetry are implemented but no model timings executed.
Run0010.268944490s +run0026.506816427s =6.775760917s parent wall; no watchdog kill.

## Result interpretation

Run002 CUDA reported free<5120MiB before model allocation. Exact free/total bytes
were not persisted before raising. Parent NVIDIA telemetry reported5920MiB before
that point, and later observation again5920MiB. Causes cannot be disambiguated
from these records. No model OOM or kernel incompatibility was observed.

The raw `backend=REFERENCE_ONLY` is the worker's pre-import failure classification;
only CPU reference correctness was established elsewhere. It is not evidence of
reference GPU speed or optimized support failure. All latency/throughput/peak
model VRAM/optimizer/quality fields are missing because they were not executed.
No favorable partial performance subset exists. A remains baseline; B remains an
unqualified candidate; no winner or frontier-model claim.
