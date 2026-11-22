# A002 prospective source correction R001

2026-11-22. Before any A002 campaign/claim or PASS_PRE_RUN. e7f52a9 froze the
initial reviewed candidate; independent review then found a remaining ownership
race. Original AMENDMENT/CONFIG/SOURCE_SHA256 and all preparation logs remain
immutable. This linked record supersedes only current A002 implementation/test
hashes via SOURCE_SHA256_R001.json and a new corrective source commit.

Mask SIGALRM only during WNOHANG waitpid plus successful owned-PID retirement.
Restore it immediately, before any wait-loop sleep/logging. This prevents an
alarm between reaping and registry removal from targeting a reused PID. Add a
CPU test delivering a pending alarm in exactly that window. Also move the Git
metadata helper before campaign claim, so no unguarded helper creation occurs
after claiming but before the monotonic campaign clock starts.

No numerical code, FLA source, models, configuration, shapes, tolerance, limits
or GPU stage order changed. Same512MiB/1024MiB/300s,3s NVIDIA query allowance,
terminal299.95s emergency guard, no retry. Fresh exact-source independent
PASS_PRE_RUN remains mandatory. Reviewer sandbox has no GPU exposure; its review
is source/CPU approval for the independently logged full-access RTX4050 executor,
not an independent assertion that reviewer executed or observed CUDA.
