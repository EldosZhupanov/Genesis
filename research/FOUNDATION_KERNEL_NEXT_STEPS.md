# After FOUNDATION-KERNEL-003 — prospective options

2026-11-19. Current result: **CONSTRAINT_BLOCKED**, not an observed SM89
incompatibility. [Report](FOUNDATION_KERNEL_GATE_003.md).

Recommended continuation: a separately identified, immutable prospective amendment
accepting up to512MiB additional PyTorch allocated bytes (536870912), retain at
least1024MiB free CUDA bytes and300s whole GPU campaign limit. The standard
Triton3.7.1 autotuner needs a256MiB L2-flush tensor alone; worst modelled total with
128MiB allowance is407392256bytes=388.51953125MiB, leaving123.48046875MiB under512.
That allowance is a planning margin, not a guarantee. Exact intake bytes, lifetime
allocated peaks, reserved bytes, errors and post-operation free bytes must be
durable before decisions. No automatic cap increase, no allocation stress test.

Before execution:

1. Accept/freeze the new memory contract in a new amendment/config; preserve the
   blocked256MiB record and old Gate0015120MiB readiness threshold.
2. Recheck same wheel/extracted-file hashes, versions, current GPU/UUID/SM89 and
   free bytes inside the bounded worker. No automatic package updates.
3. Independently review the prospective runtime instrument; present tool is guarded
   and **unexecuted**, not a certified harness. Reconfirm compiler instrumentation,
   absolute watchdog, final-status reconciliation and memory enforcement.
4. One campaign: allocation→SDPA→recurrent→continuation→chunk→gradients→BF16→
   bounded timings. Stop on the first observed failure, preserve witnesses and logs.
   No optimizer/model work, retries, extra seeds or budget extension.

Alternative if256MiB must remain: statically investigate official fixed/cached
FLA kernel configurations that can avoid autotuning, verify any SM89 support and
declare a different exact configuration-selection path in a new protocol. This
option is **UNVERIFIED**, not a tested fallback or permission to patch dependencies.
Do not silently shrink Triton's flush tensor or replace its benchmarker.

Only a completed primitive GO can justify drafting FOUNDATION MODEL GPU GATE004:
full A/B model correctness, streaming/KV state, measured prefill/decode/memory and
stability under its own budget. No Gate004 was launched or qualified here.
