"""Prospective FP32 gate005. Preparation is CPU-only; GPU needs external approval.

Unchanged003 logger and001 mathematical worker; new600s orchestration only.
Parent imports are stdlib/local stdlib-only modules. No GPU work at import.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
ENTRY_STARTED = time.monotonic()
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from tools import foundation_fp32_backward003 as legacy
from tools import audit_foundation_fp32_jit004 as cache_audit

prior = legacy.prior
base = legacy.base
DESIGN = ROOT / 'experiments/FOUNDATION-FP32-BACKWARD-005'
RESULT = ROOT / 'results/foundation_fp32_backward_005'
PRIVATE_CACHE = base.DEPS / 'triton_fp32_backward005_run001'
ORIGINAL_WORKER = legacy.worker
EXPERIMENT = 'FOUNDATION-FP32-BACKWARD-005'
CHANGES = dict(experiment=EXPERIMENT, execution_authorized=False,
               budget_s=600, work_s=570, cleanup_s=590, cooperative_s=560)


def settings():
    cfg = base.read(DESIGN / 'CONFIG.json')
    expected = base.read(ROOT / 'experiments/FOUNDATION-FP32-BACKWARD-003/CONFIG.json')
    expected.update(CHANGES)
    if cfg != expected:
        raise ValueError('005 differs from frozen003 beyond approved prospective fields')
    if max(x['estimated_allocated_bound_bytes'] for x in cfg['memory_estimates']) > cfg['max_additional_allocated_bytes']:
        raise MemoryError('Static memory estimate exceeds cap')
    return cfg


def bind():
    # In-process routing only. No old file or official source is edited.
    legacy.DESIGN = DESIGN
    legacy.RESULT = RESULT
    legacy.PRIVATE_CACHE = PRIVATE_CACHE
    legacy.settings = settings
    legacy.bind()


class Supervisor(prior.Supervisor):
    def __init__(self, output, *, budget=600, work=570, cleanup=590, campaign_started=None):
        legacy.require_single_thread()
        prefix = 0 if campaign_started is None else time.monotonic() - campaign_started
        # Reserve250ms for interpreter startup before this module, just as003.
        reserve = .25 if campaign_started is not None else 0
        super().__init__(output, budget=budget-prefix-reserve, work=work-prefix, cleanup=cleanup-prefix)
        # All owned children, including optional telemetry, settle by cleanup590.
        self.final_end = min(self.final_end, self.cleanup_end-.1)
        self.log('single_thread_verified', tasks=legacy.require_single_thread(), prefix_s=prefix,
                 campaign_started=campaign_started, cleanup_all_owned_by=self.cleanup_end)

    def log(self, event, **data):
        try:
            return super().log(event, **data)
        except TimeoutError:
            raise
        except Exception as error:
            raise legacy.JournalFailure('Parent journal: '+str(error)) from error

    def execute(self, *args, **kwargs):
        legacy.require_single_thread()
        return super().execute(*args, **kwargs)


def reconcile(worker, events, error, elapsed, cleanup_errors, telemetry):
    """Own600s classification; never inherit001/003's300s comparison."""
    result = prior.derive_status(worker, events)
    result.update(OVERALL_PRIMITIVE_GATE='PARTIAL', BF16='NOT_TESTED')
    complete = len([e for e in events if e['stage'] == 'gradient_pass']) == 4
    final_memory = any(e['stage'] == 'allocator_bytes' and e.get('where') == 'final_observation' for e in events)
    if result.get('MEMORY') == 'PASS' and not (complete and final_memory):
        result['MEMORY'] = 'PARTIAL'
    if result.get('LOGGER_INTEGRATION') == 'HARNESS_LOGGING_FAIL' or error and error.get('type') == 'JournalFailure':
        result['LOGGER_INTEGRATION'] = 'HARNESS_LOGGING_FAIL'
    expected_exit = bool(error and error.get('type') == 'RuntimeError' and error.get('message') == 'worker exit 2'
                         and result.get('first_error'))
    result['SUPERVISOR'] = ('FAIL' if cleanup_errors else 'PASS' if
                            (not error or expected_exit) and elapsed < 600 else 'PARTIAL')
    failed = result.get('FP32_GATE') == 'NO-GO' or result.get('LOGGER_INTEGRATION') == 'HARNESS_LOGGING_FAIL' or any(
        result.get(k) == 'FAIL' for k in ('CUDA_INTAKE', 'FP32_BACKWARD', 'GRADIENTS', 'MEMORY'))
    qualified = complete and final_memory and all(result.get(k) == 'PASS' for k in
        ('CUDA_INTAKE', 'FP32_BACKWARD', 'GRADIENTS', 'MEMORY', 'STEADY_TIMING', 'LOGGER_INTEGRATION', 'SUPERVISOR'))
    result['FP32_GATE'] = 'NO-GO' if failed else 'GO' if qualified and not error and not cleanup_errors and elapsed < 600 else 'PARTIAL'
    result.update(parent_first_error=error, whole_elapsed_s=elapsed, cleanup_errors=list(cleanup_errors),
                  TELEMETRY_COMPLETENESS='PARTIAL' if any(t['status'] == 'PASS' and t.get('stdout', '').strip() for t in telemetry) else 'UNAVAILABLE',
                  telemetry_results=telemetry,
                  telemetry_scope='Optional post-worker snapshots only; not concurrent operator conditions')
    return result


def verify_approval(path):
    """File records a NEW owner decision; preparation never creates this file."""
    if path is None:
        raise PermissionError('EXECUTION_NOT_AUTHORIZED: separate owner approval required')
    approval = base.read(path)
    manifest = DESIGN / 'EXECUTION_MANIFEST.json'
    expected = dict(experiment=EXPERIMENT, decision='AUTHORIZE_ONE_GPU_CAMPAIGN',
                    execution_manifest_sha256=base.sha(manifest), max_campaigns=1,
                    budget_s=600, work_s=570, cleanup_s=590,
                    max_additional_allocated_bytes=536870912, min_cuda_free_bytes=1073741824)
    if any(approval.get(k) != v for k, v in expected.items()) or not approval.get('owner_instruction'):
        raise PermissionError('EXECUTION_NOT_AUTHORIZED: approval binding/limits mismatch')
    review = base.read(DESIGN / 'PRE_RUN_REVIEW.json')
    execution = base.read(manifest)
    if review.get('status') != 'PASS_PRE_RUN' or execution['source_map_sha256'] != base.sha(DESIGN / 'SOURCE_SHA256.json'):
        raise PermissionError('Missing exact source-bound review')
    if execution['pre_run_review_sha256'] != base.sha(DESIGN / 'PRE_RUN_REVIEW.json'):
        raise PermissionError('Review changed after execution manifest')
    return approval


def verify_seed():
    seed = base.read(DESIGN / 'CACHE_SEED.json')
    cache_audit.verify(seed['sha256'], PRIVATE_CACHE)
    members = {str(p.relative_to(PRIVATE_CACHE)) for p in PRIVATE_CACHE.rglob('*') if p.is_file()}
    if members != set(seed['sha256']):
        raise ValueError('Private005 cache changed before execution')
    for g in seed['groups']:
        gd = PRIVATE_CACHE / g['directory']
        cache_audit.child_refs(gd, base.read(gd / ('__grp__'+g['name']+'.json'))['child_paths'])
    return seed


def require_clean_frozen_git(output):
    # The watchdog must be armed before expensive preflight. Its two NEW log
    # files are the only permitted dirty entries, never arbitrary run content.
    records = subprocess.check_output(['git', 'status', '--porcelain', '-z', '--untracked-files=all'],
                                      cwd=ROOT, timeout=3).decode().rstrip('\0').split('\0')
    records = [r for r in records if r]
    allowed = {'?? '+str((output / name).relative_to(ROOT)) for name in ('parent.jsonl', 'HARD_DEADLINE.jsonl')}
    if any(r not in allowed for r in records):
        raise RuntimeError('Clean frozen Git required; only owned supervisor startup logs are allowed')
    return records


def worker(output, started):
    bind()
    return ORIGINAL_WORKER(output, started)


def cpu_mock_worker(output, started):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU mock requires CUDA_VISIBLE_DEVICES empty')
    bind()
    from tools import foundation_fp32_mock003 as mock
    legacy.worker = worker  # mock executes this005 entry, then unchanged003 body.
    legacy.snapshot(output / 'CPU005_ENTRYPOINT.json', dict(experiment=EXPERIMENT, scope='CPU_MOCK_NOT_GPU',
                    entrypoint=__file__, source_sha256=base.sha(Path(__file__))))
    return mock.execute(output, started)


def emergency_record(s, phase, error):
    """Already-open fd survives broken JSON snapshots/journal paths."""
    record = dict(event='FINALIZATION_FAILURE', phase=phase, type=type(error).__name__,
                  message=str(error), traceback=traceback.format_exc(), monotonic=time.monotonic())
    try:
        os.write(s.emergency_fd, (json.dumps(record)+'\n').encode())
        os.fsync(s.emergency_fd)
    except BaseException:
        os.write(2, ('FINALIZATION_FAILURE '+repr(record)+'\n').encode())
    return record


def settle_or_terminal(s):
    """Never disarm or normally return while owned PID identities remain live."""
    if not s.owned:
        return
    s.fail(RuntimeError('Owned processes remain at finalization'))
    for pid in list(s.owned):
        try:
            s.cleanup_pid(pid, deadline=min(s.cleanup_end, s.hard_end))
        except BaseException as error:
            s.cleanup_errors.append(repr(error))
            emergency_record(s, 'owned_cleanup', error)
    if not s.owned:
        return
    # A failed cleanup is never PASS or normal process exit. Kill only pinned,
    # still-registered identities; keep the terminal alarm through settlement.
    for pid in sorted(s.owned):
        for kill in (os.killpg, os.kill):
            try:
                kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    emergency_record(s, 'OWNED_UNSETTLED_TERMINAL', RuntimeError(str(sorted(s.owned))))
    signal.setitimer(signal.ITIMER_REAL, max(.000001, s.hard_end-time.monotonic()))
    while True:
        signal.pause()  # Hard guard records failure/kills owned groups/exits124.


def finalize(s, output, started):
    """The production and CPU mock parents share this fault-tested finalizer."""
    failures = []
    status = None
    events = []
    try:
        s.finish(restore=False)
    except BaseException as error:
        s.fail(error); failures.append(emergency_record(s, 'supervisor_finish', error))
    settle_or_terminal(s)
    try:
        if (output / 'WORKER_SUMMARY.json').exists():
            status = base.read(output / 'WORKER_SUMMARY.json')
        events = legacy.events_at(output)
    except BaseException as error:
        s.fail(error); failures.append(emergency_record(s, 'summary_or_events_read', error))
    try:
        summary = reconcile(status, events, s.first_error, time.monotonic()-started, s.cleanup_errors, s.telemetry_records)
    except BaseException as error:
        s.fail(error); failures.append(emergency_record(s, 'status_reconciliation', error))
        summary = base.initial_status()
        summary.update(FP32_GATE='NO-GO', parent_first_error=s.first_error)
    for filename in ('WATCHDOG.json', 'SUMMARY.json'):
        if failures:
            summary.update(LOGGER_INTEGRATION='HARNESS_LOGGING_FAIL', FP32_GATE='NO-GO',
                           finalization_failures=failures, parent_first_error=s.first_error)
        data = (dict(first_error=s.first_error, owned_remaining=sorted(s.owned), cleanup_errors=s.cleanup_errors,
                     whole_elapsed_s=time.monotonic()-started, finalization_failures=failures)
                if filename == 'WATCHDOG.json' else summary)
        try:
            legacy.snapshot(output / filename, data)
        except BaseException as error:
            s.fail(error); failures.append(emergency_record(s, 'save_'+filename, error))
    if failures:
        summary.update(LOGGER_INTEGRATION='HARNESS_LOGGING_FAIL', FP32_GATE='NO-GO', finalization_failures=failures,
                       parent_first_error=s.first_error)
    return summary


def run(output, authorization):
    # No claim, directory, CUDA or NVIDIA operation without separate approval.
    legacy.require_single_thread()
    cfg = settings()
    approval = verify_approval(authorization)
    if output != (RESULT / 'run001').resolve():
        raise ValueError('Fixed independent run001 only')
    if output.exists() or (RESULT / 'CAMPAIGN_CLAIM.json').exists():
        raise FileExistsError('Consumed claim or existing output; no retry/resume')
    # Arm absolute watchdog BEFORE expensive hashing/package/Git checks.
    s = Supervisor(output, campaign_started=ENTRY_STARTED)
    summary = None
    try:
        review = base.read(DESIGN / 'PRE_RUN_REVIEW.json')
        source = base.read(DESIGN / 'SOURCE_SHA256.json')
        cache_audit.verify(source['sha256'])
        if review['source_map_sha256'] != base.sha(DESIGN / 'SOURCE_SHA256.json'):
            raise ValueError('Review/source binding mismatch')
        cache_audit.verify(base.read(DESIGN / 'PRESERVED_FILES.json')['sha256'])
        # Original003 and originalA002/private001/002 byte checks, no GPU import.
        if cache_audit.audit() != base.read(ROOT / 'results/foundation_fp32_jit_cache_audit_004/run002/AUDIT.json'):
            raise ValueError('History/cache/dependency provenance differs from independently reviewed004')
        dep = base.verify_wheels()
        if dep['installed_versions'] != cfg['expected_versions']:
            raise ValueError('Dependency drift')
        verify_seed()
        startup_records = require_clean_frozen_git(output)
        subprocess.run(['git', 'merge-base', '--is-ancestor', review['source_commit'], 'HEAD'], cwd=ROOT,
                       check=True, timeout=3)
        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True, timeout=3).strip()
        with (RESULT / 'CAMPAIGN_CLAIM.json').open('x') as f:
            json.dump(dict(experiment=EXPERIMENT, pid=os.getpid(), output=str(output),
                           authorization_sha256=base.sha(authorization), git_commit=head), f)
            f.flush(); os.fsync(f.fileno())
        env = {**os.environ, **cfg['environment'], 'TRITON_CACHE_DIR': str(PRIVATE_CACHE),
               'GENESIS_FP32_PARENT_PID': str(os.getpid()), 'GENESIS_FP32_005_AUTHORIZATION': str(authorization),
               'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1'}
        legacy.snapshot(output / 'metadata.json', dict(experiment=EXPERIMENT, git_commit=head,
            git_dirty=bool(startup_records), git_frozen_inputs_clean=True, owned_startup_git_entries=startup_records,
            source_map_sha256=base.sha(DESIGN / 'SOURCE_SHA256.json'), config=cfg, authorization=approval,
            execution=dict(command_line=sys.argv, timeout_seconds=600, seeds=[], fixture_mode='Frozen original FP32 fixtures'),
            started_monotonic=ENTRY_STARTED, environment={k: env[k] for k in (*cfg['environment'], 'TRITON_CACHE_DIR')}))
        s.execute([sys.executable, '-B', __file__, 'worker', '--output', str(output), '--started', str(ENTRY_STARTED)],
                  'worker', env=env, worker=True)
    except BaseException as error:
        s.fail(error)
    finally:
        try:
            if s.worker_started:
                s.telemetry('uuid,name,driver_version,memory.total,memory.used,memory.free', 'device', timeout=3)
                s.telemetry('temperature.gpu,clocks.sm,clocks.mem,power.draw', 'thermal', timeout=3)
        except BaseException as error:
            s.fail(error)
        try:
            summary = finalize(s, output, ENTRY_STARTED)
            print(json.dumps(summary, indent=2), flush=True)
        finally:
            settle_or_terminal(s)
            s.restore()
    return 0 if summary and summary['FP32_GATE'] == 'GO' else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['run', 'worker', 'cpu-mock-worker'])
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--started', type=float)
    p.add_argument('--authorization', type=Path)
    args = p.parse_args()
    if args.mode == 'run':
        return run(args.output.resolve(), args.authorization)
    if args.started is None:
        p.error('--started required')
    if args.mode == 'cpu-mock-worker':
        return cpu_mock_worker(args.output.resolve(), args.started)
    verify_approval(os.environ.get('GENESIS_FP32_005_AUTHORIZATION'))
    return worker(args.output.resolve(), args.started)


if __name__ == '__main__':
    raise SystemExit(main())
