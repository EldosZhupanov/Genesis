# Pre-freeze development evidence

CPU_INTEGRATION_001 and *_TESTS_001 were created before final source corrections;
they are retained development evidence, not source-bound final qualification.
First mock integration summary omitted a CPU-scope field although all events and
CPU_MOCK_ONLY.txt identified CPU execution; no real GPU work occurred. Corrected
prospectively in002: summary explicitly CPU_MOCK_NOT_GPU/GPU_BF16 NOT_TESTED.

Independent review found finalizer failure could demote BF16_GATE but leave
OVERALL_PRIMITIVE_GATE GO after a failed final snapshot. Fixed before freeze;
new actual-finalizer tests inject WATCHDOG/SUMMARY failure and require demotion.
Further pre-freeze corrections: nativefinal threshold/status assertions, exact
per-regime beta/logalpha validation, compiler-call counter instead of unique-hash
count during timing, static dependency review binding at future execution.
These are harness corrections, not numerical tolerances or official-kernel edits.

Nine frozen FP32005post-run regression FAILs and raw whitespace evidence remain
unaltered under their original paths. No old test or canonical claim was removed.
Current phase-aware tests use temporary directories and distinguish pre-run exact
cache membership from post-run new files with unchanged seed hashes.
