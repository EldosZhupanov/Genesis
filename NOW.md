# FOUNDATION FP32 BACKWARD002 — 2026-11-22

PARTIAL: CUDA-first intake PASS, Python logger failure before backward.
Read research/FOUNDATION_FP32_BACKWARD_002.md and
research/FOUNDATION_FP32_NEXT_STEPS_002.md. Branch research/foundation-fp32-backward-002.
Source132a8bb3, approvald34b3e3, immutable rawa5ed971; one claim consumed.

20.02s outer, one worker, 5 verified inherited CUBIN hits (0.132788847s cache-call
sum, not kernel latency). Native SM89/UUID correct; free5318377472B intake,
5104467968B final; peak allocated173568B/reserved2097152B. MEMORYPARTIAL:
observed forward path within limits, backward/autotune not qualified.
Backward/gradients/steady timing/BF16 NOT_TESTED; overall primitive PARTIAL.
First TypeError duplicate path argument in inherited save->emit->append; raw
phaseFAIL preserved. No numerical/JIT/SM89/OOM failure established.

Historical artifacts/cache unchanged. One orphan forward file passed post-freeze
CPU forensics; journal not backfilled. Independent review admits missing logger
integration pre-run. New logger proposal passes8CPUtests and full-worker CPU mocks;
not installed in frozen002, no GPU retry. Full CPU-suite failures/warnings retained.
Final split-process validation218PASS/5SKIP; fork warnings remain; old tests unchanged.
Next: new version/logger binding and integrated CPU regression, frozen review,
separate explicit campaign authorization. No BF16/models/Gate004/train/push.

---

Previous live handoff retained below.

# Current state — 2026-11-22

FOUNDATION-FP32-BACKWARD-001: PARTIAL BEFORE GPU WORKER.
Read research/FOUNDATION_FP32_BACKWARD_001.md and research/FOUNDATION_FP32_NEXT_STEPS.md.
Branch research/foundation-fp32-backward-001; sourcebacb5cd,review0228dd8,raw47b7ab4.

One new claim/attempt consumed. Mandatorybefore_deviceSMI completion/observation
notregisteredsuccessfulbefore2.9sworkwindowwithin3stotalallowance.100bytesvalid
GPUstdout exists; no causeattribution todriver vsparentlatency.0workers/0kernels/
0numericalwitnesses.Outer8.44s,parent7.110147294s,cleanupowned[]/errors[].
FP32_FORWARD inheritedvalidatedA002; backward/gradients/timing/BF16NOT_TESTED,
MEMORYPARTIAL; overallprimitivePARTIAL. No CUDAintake/finalmemory inthiscampaign.

13CPUtestsPASS2.11s; independent13PASS2.49s;2CPUoracles/sixgradientspreflightPASS.
1088protected/462oldcache/456privateseed/75source/17rawhashesPASS. OldA002claims,
raw/checkpoints/cache andmissing001intact. Privatecachecopiednotexecuted.
Do not removeclaims, retryrun001, useleftoverseconds, startBF16/modelA/B/Gate004,
train/optimize/addseeds/cloud/push. A mandatorybaseline,Bcandidate,Cdeferred.

Nextproposalonly: newprospectiveorchestration withCUDAintakeworkerfirst and
externalSMItelemetryseparate/nonblockingfornumericgate; retainallprimaryCUDA,
math,memory/deadlinefailures. SameFP32matrix/tols/512MiB/1024MiB/300s, exact
source-boundreview andnewexplicitone-attemptauthorization required.
