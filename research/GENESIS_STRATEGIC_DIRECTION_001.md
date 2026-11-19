# GENESIS strategic direction001

Owner direction recorded on2026-11-19 from the user's supplied strategic report.
This document records project intent. It does not validate every publication,
model name,benchmark figure or historical interpretation in that report.

## Mission

Build a reproducible technology for developing strong AI: architecture,data,
training,post-training,reasoning,tools,evaluation and measured scaling. Success is
useful capability,reliability and quality per available compute,not the number of
novel modules. Frontier systems are an ambition,not a promised local result or a
substitute for a reproducible comparison target.

## Three distinct layers

1. **GENESIS Core:** trainable model. A modern Dense GQA Transformer is mandatory
   baseline/alternative;B(3GDN:1globalGQA,denseSwiGLU) is preferred for qualification,
   not an established winner. MoE and additional fast-weight mechanisms are deferred.
2. **Training Factory:** versioned permitted data,shared real tokenizer,pretraining,
   stable checkpoints,scaling evidence and eventually controlled post-training.
3. **Intelligence System:** tool execution,state,external memory,verification and
   evaluation on real tasks. A runtime using existing open weights is separate
   from a claim to have trained a new foundation model.

These layers may have separate development tracks. Agent success must not be
attributed to model architecture without matching tools,inference budget,attempts
and evaluation. Building all three complete platforms at once is not the next task.

## Evidence gates

| Gate | Required evidence before expanding |
|---|---|
| G1 Systems | CUDA observability,optimized operator correctness,streaming,gradients and real memory/time |
| G2 Language A/B | Same shared text/tokenizer;parameter/token and actual cost accounting;held-out loss and quality |
| G3 Data and scaling | Provenance,licenses,deduplication/holdout protection;multiple small scales and measured costs |
| G4 Larger base model | Explicit compute/data budget and demonstrated stable gains over A and useful public baselines |
| G5 Post-training | SFT/outcome/RLVR improvements transfer to unseen tasks;reward hacking and cost controls |
| G6 Agent capability | Reliable completion of longer real tool tasks at controlled cost;scale/MoE only where justified |

Technical completion alone does not pass a gate. Parameter equality does not mean
equal compute;more inference attempts do not establish a stronger base model.
MQAR and EXP001/002/003 remain retained diagnostic evidence rather than the main
definition of general intelligence. No old negative result is relabeled as success.

## Immediate priorities and present state

CUDA Diagnostic002 completed: exact5072MiB CUDAfree,0/0allocator;unchanged5120MiB
minimum misses48MiB in3/3. Paired NVIDIAfree5840MiB,gap768MiB. See
[the audited result](FOUNDATION_CUDA_DIAGNOSTIC_002.md). Underlying accounting
mechanism remains partly unresolved;optimized GDN has not executed.

Next engineering proposal is a small prospectively budgeted optimized-kernel
qualification. After G1,prepare a limited licensed text corpus,real tokenizer and
language evaluation before an A/B pretraining pilot. Develop an evaluation plan
for any independent open-weight agent track without confusing it with new-model
quality. Large scraping,training,RL or multi-GPU infrastructure is not evidence
that the preceding gates passed.

The user report's DataComp-LM,Chinchilla,OLMo,post-training/RL and evaluation
references are a future source-review queue. Local prior-art/foundation audits
remain the authority for verified facts. New numerical or frontier-level claims
need their own primary-source checks and independent measurements.
