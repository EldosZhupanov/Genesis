# FOUNDATION-FP32-BACKWARD-001 — one attempt, PARTIAL before GPUworker

[Report](../../research/FOUNDATION_FP32_BACKWARD_001.md),
[prospective protocol](../../experiments/FOUNDATION-FP32-BACKWARD-001/PROTOCOL.md),
[next proposal](../../research/FOUNDATION_FP32_NEXT_STEPS.md).

Sourcebacb5cd; pre-runapproval0228dd8; rawfreeze47b7ab4. Claimconsumed, no retry.
First mandatory NVIDIAcompletion/observation deadline stoppedbeforeworker.
Valid100byteGPUstdout exists; no registeredsuccessfulexitbefore2.9sworkwindow.
No GPUgradient/witness/compilation/timing or campaignmemory measurement exists.
FP32FORWARD remains inheritedA002; overallprimitivePARTIAL.

Safe CPU-only replay from canonical repository:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B tools/audit_foundation_fp32_backward001.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m pytest -q tests/test_foundation_fp32_backward001.py
```

Original campaign command is provenance only, **do not replay**:

```text
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B tools/foundation_fp32_backward001.py run --output results/foundation_fp32_backward_001/run001
```

RAW_SHA256 covers17claim/launch/run files. Source/config, both CPUoracle tensors
and cache seed hashes live in the frozen experiment directory. CUDA preflight
in preparation/ENVIRONMENT.json is separate from missing campaignmeasurements.
CPU_RAW_AUDIT PASS validates raw fidelity, not backward correctness.
