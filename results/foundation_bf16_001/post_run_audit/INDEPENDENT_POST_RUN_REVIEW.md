# Independent read-only post-run audit — PASS

Reviewer `/root/bf16_pre_run_review`, delivered2026-11-26. This is a transcription
of an independent agent review, not a cryptographic identity signature.
Raw freeze73c64024be4d36aae0fa57d217b22f9276e372a7; raw manifest SHA256
`e3cabb8462886723f324ecf484f1536f59575679a1d2d799353d124521d954f7`.
No blocking failure found. No GPU/API/NVIDIA/FLA/Triton import/JIT by reviewer.

Independently recomputed64FP64reference records,104GPUcomparisons and104precision
decompositions. All48gradient comparisons against both references pass original
tolerances. Both regimes' gradient repeats bitwise identical.32+32continuation
output/state differences0. Six gradients finite/nonzero and correct dtypes.

|Gradient|max abs|max relativeL2|max allowance ratio|
|---|---:|---:|---:|
|q|5.098131722e-6|.005213596|.160081199|
|k|1.713878016e-5|.006110466|.552995521|
|v|1.326846708e-5|.005090386|.194664164|
|log(alpha)|3.154159056e-5|.000618142|.023343864|
|beta|7.154335283e-6|.001721346|.077869685|
|initial state|1.602652711e-6|.007857745|.066318281|

Worst recurrent output/state absolute errors .0019306810146758613/
2.8327373302605707e-7; chunk output/state .005755231439699589/
.0044228219108463085. No tolerance changes.

343source/97CPUevidence/1552history/39raw hashes verified.596originalcache and
595private seed files unchanged.65compiler returns match completeSM89/Triton3.7.1
metadata and recorded CUBIN hashes:63cold+2inherited exact hits,83.893720472s total
compiler-call wall, longest6.679160986s.136complete groups/20autotunes/1109files,
63newgroups. Complete CUBIN candidates are not independently qualified runtime
selections; no blanket reuse or per-candidate numerical PASS claim.

Peakallocated268652544B (256.20703125MiB), peakreserved270532608B (258MiB).
Intakefree5318377472B, final/minimum sampled5020581888B (4788MiB).
Finalallocated124928B/reserved270532608B: do not claim zero/all tensors released.
Frozen runtime comment about locals leaving frame is inaccurate; live references
remain at the snapshot. Preserve actual evidence and old code unchanged. This
does not invalidate lifetimepeak/nativefree budget checks.

Campaign118.133540473s; watchdog118.135948631s; outer118.276138542s. One worker,
two optional telemetry children, all exited/settled; cleanup_errors[], no deadline
marker or first error. Exact authorization/command bindings PASS.

Median CUDA-event operator-region ms: unit recurrent1.899392/chunk2.964576/
backward4.616192; negative1.818912/2.889280/5.082112. Samples vary considerably;
post-worker clocks/temperature do not characterize measurement conditions.
Compiler-call wall is not pure compilation time. No speedup/stability/energy claim.

Verdict: BF16 primitive PASS within frozen small configuration. Combined inherited
FP32+new BF16 primitive gate GO in this scope. FullA/B and Gate004 unqualified.
