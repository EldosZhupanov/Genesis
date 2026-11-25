# Read-only dependency map and scope

New BF16 numerical worker: tools/foundation_bf16_001.py.
Parent-only import closure: BF16 prepare helper(stdlib), FP32005 -> FP32003 ->
FP32002/001/A002 supervision; no Torch/FLA/Triton imports at module import.
Reuse005Supervisor + settle_or_terminal/emergency_record; reuse003WitnessJournal
and fsynced snapshot; reuse eventlog repair and sample_memory/compare.
Mathematical oracle: src/genesis/foundation_gdn.py scan/triangular_chunk.
Official source: cached reviewed wheel fla/ops/gated_delta_rule/{chunk,fused_recurrent}.py
and common/chunk_delta_h.py, gated_delta_rule/wy_fast.py. No changes to these files.
New mock: tools/foundation_bf16_mock001.py; real worker call with explicit backend,
CUDA methods patched only in that CPU process, no actual third-party GPU imports.
New preparation helper: cache inspection/copy and two FP64 oracle fixture creation.
New tests: separate stdlib supervisor and Torch-worker suites; hermetic temp claims.

Do not touch historical files, claims, original/private FP32 caches, checkpoints,
modelA/B implementations, dependencies, prior protocols/tolerances or frozen tests.
Only new BF16001paths/tests/tools plus live NOW/STATUS/research_log allowed.
