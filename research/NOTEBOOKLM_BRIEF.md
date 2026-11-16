# NotebookLM research intake — 2026-11-16

## Connection status

No notebook was created, read or modified by this agent. Your signed-in browser
session does not automatically expose its tabs to this tool session. No callable
NotebookLM/browser controller or local debugging endpoint on 9222/9223 was found.
This does not say your Windows browser is closed or signed out.

A TinyFish browser plugin was suggested through the available app catalog; it
is not connected. It uses a separate cloud browser and does not inherit your
local Google login. NotebookLM compatibility has not been verified. Installing
it is optional; literature research does not depend on it. Do not send cookies,
passwords or tokens into chat.

Google documents a [NotebookLM Enterprise API](https://docs.cloud.google.com/gemini/enterprise/notebooklm-enterprise/docs/api-notebooks),
requiring the corresponding license and permissions. Ordinary web login alone
does not provide that API access. Thus the original blanket statement that no
public API exists needs this qualification. The suggested Antigravity `/browser`
command has not been verified here.

## Import into your already-open notebook

Use the notebook's Add sources / website links option and paste the newline list
in [notebooklm_sources.txt](notebooklm_sources.txt). Google documents support for
website URLs, PDFs, Markdown and multiple URLs separated by newlines in its
[source-import help](https://support.google.com/gemininotebook/answer/16215270?hl=en).
If a publisher page imports only its abstract, import the paper PDF linked there
and check that equations and references were ingested. Do not equate an imported
abstract with a full-paper review.

Use Fast Research / Deep Research if present in your account. Interface and
availability may vary. Import our audit as **our working claims**, not as an
independent scientific source. NotebookLM answers need source/section checking;
it cannot certify completeness of a literature search or worldwide novelty.

## Focused research prompt

> Research the closest prior art to a neural fast-weight memory with
> e_t=v_t−S_(t−1)k_t, a write gate depending on normalized residual magnitude
> relative to an EMA, momentum M_t=μ_t M_(t−1)+β_t e_t k_t^T,
> S_t=α_t S_(t−1)+M_t, and local causal attention. Cutoff: 2026-11-16.
>
> Try to refute novelty and usefulness. Compare Gated DeltaNet, Titans, TTT,
> MIRAS, ATLAS, Nested Learning/Hope, older surprise-gated RNNs, and relevant
> follow-up or negative results. For every relation cite the exact primary paper,
> version, section/equation and official code if available. Separate exact
> equivalence, special case, related principle, and unverified conjecture.
>
> Distinguish internal recurrent fast weights from external agent memory stores.
> Investigate whether surprise preferentially writes unpredictable distractors;
> distinguish information novelty from task relevance. Look for controlled
> associative-recall/overwrite tests and counterexamples.
>
> Account for BOTH memory and momentum matrices, cached keys/values, precision,
> gradients and workspaces. Separate streaming state, training memory, kernel
> throughput and end-to-end runtime. Does state-dependent gating obstruct the
> published parallel scan/chunk algorithm? What assumptions are required?
>
> Return a claim–evidence–counterevidence table, a list of missing primary sources,
> and the smallest experiment that distinguishes the proposal from its closest
> baseline. Mark abstracts, preprints, peer-reviewed papers and author-reported
> measurements explicitly. Do not infer novelty from an unsuccessful search.
> Do not claim improvements without matched experiments.

## Coverage and limits

The 13-link intake prioritizes memory, recurrence, learning and valid recall
evaluation. It is deliberately not a claim to collect every AI architecture.
The original `GENESIS_LAB_RESEARCH/sources.md` remains a broader discovery index
for attention kernels, MoE, adaptive depth and optimizers. Its numeric claims,
code/weight licenses and publication metadata require paper-specific checks
before reuse. Keep those directions separate from the current memory hypothesis.

Research sequence: nearest mathematical prior art → task validity → one controlled
mechanism → end-to-end measurement. More collected links alone do not establish
novelty or justify a larger model.
