# FOUNDATION-KERNEL-003 A002 — one campaign, PARTIAL

Canonical `/home/eldos/genesis_lab`, claimUTC2026-11-22T10:19:28Z, source f29de69.
Raw freeze7561f70. Full-access environment restored; actual RTX4050SM89 executes
pinned FLA0.6.0 generic Triton, no sequential GPU reference fallback.

- `run001/`: immutable GPU/native/compiler/process journals and250tensor witnesses.
- `RAW_SHA256.json`:482file freeze, including478run files and4launch receipts.
- `LAUNCH_EXIT.json` /`LAUNCH_outer_time.txt`: exit2, outerwall280.96s.
- `preparation/`: prospective CPU successes **and failures**, environment proof.
- `EVIDENCE_STATUS.json`: derived FP32 matricesPASS/overallPARTIAL. Raw parent
  componentNOT_TESTED placeholders remain unchanged because worker summary missing.
- `CPU_WITNESS_AUDIT_FINAL.json`: reproducible all-witness/two-oracle CPU audit.
- `INDEPENDENT_RAW_REVIEW.json`: independent agent recomputation, no GPU rerun.

Registered192comparisonsPASS. FP32recurrent16/16 andchunk16/16PASS. Interrupted
while compiling first backward; gradients/BF16/steady timing absent. Memory records
satisfy observed limits but final/lifetime qualification unavailable. No OOM or
unsupported-hardware error observed. No architectural performance/quality claim.

CPU reproduction (no FLA/Triton import/CUDA initialization):

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B tools/audit_foundation_kernel003_a002.py
```

Original GPU launch for provenance only, **do not replay**:

```text
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tools/foundation_kernel003_a002.py run --output results/foundation_kernel_003/A002/run001
```

A002 authorization consumed. Exclusive CAMPAIGN_CLAIM forbids rerun/another output
directory. Preserve it. A different campaign needs explicit new authorization and
prospective source/review/budget. See research/FOUNDATION_KERNEL_GATE_003_A002.md
and research/FOUNDATION_KERNEL_NEXT_STEPS_A002.md. No training/optimizer/Gate004/push.
