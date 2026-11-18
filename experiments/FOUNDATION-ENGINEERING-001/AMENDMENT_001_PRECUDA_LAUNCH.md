# Prospective amendment001 — pre-CUDA parser failure

Original protocol/source511d570 and run001 are retained. Worker was rejected by
Python at parse time: unexpected indentation of the module-level ROOT assignment,
line19. Parent lifespan0.268944490s; no worker imports, CUDA initialization, FLA
import/JIT, numerical test, model/measurement or optimizer step occurred. This is
launcher failure, not kernel incompatibility or a negative numerical result.

Root cause: a later patch accidentally indented a top-level assignment after an
earlier py_compile check. The106CPU tests did not parse/import this entrypoint.
Independent structural review also missed the syntax defect. Preserve this
qualification failure rather than counting the old test total as runnableCLI proof.

Repair only that indentation, add AST+--help regressions for all four entrypoints,
and parameterize the watchdog downward. Original models/formula/dependencies,
seeds, thresholds, measurement order, lengths/batches and stop rules are unchanged.
No inspected GPU result influenced this amendment: there were none.

Run002 has hard budget599s including all startup/JIT and cooperative stop569s,
SIGTERM589s. Combined with run001's0.268944490s, the maximum allocation is
599.268944490s<600s. No GPU benchmark retry, OOM rescue, kernel replacement,
threshold relaxation or extra workload is authorized. Any OOM/kernel/numerical
failure in run002 stops the campaign. A time cutoff is retained asINCOMPLETE.

This explicit prospective exception supersedes the local protocol's blanket
no-retry wording only for this proven pre-execution parser failure. It does not
override the user's resource limits or kernel-failure stop instruction. Freeze
the repair/amendment before any run002 worker execution; raw run001 stays immutable.
