"""Fresh stdlib-only process: supervisor/authorization tests, no ML import."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import pytest
from tools import foundation_fp32_backward005 as g


def py(code):
    return [sys.executable, '-B', '-c', code]


def test_settings_only_prospective_fields_and_no_import():
    result = subprocess.run(py('from tools import foundation_fp32_backward005 as g; import sys; '
        'assert not any(n in sys.modules for n in ("torch","fla","triton")); '
        'c=g.settings(); assert c["budget_s"]==600 and c["work_s"]==570 and c["cleanup_s"]==590; '
        'assert c["execution_authorized"] is False'), cwd=g.ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_no_authorization_refuses_before_claim_or_worker(tmp_path):
    claim = g.RESULT / 'CAMPAIGN_CLAIM.json'
    assert not claim.exists()
    output = tmp_path / 'refused'
    result = subprocess.run([sys.executable, '-B', g.__file__, 'run', '--output', str(output)],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode != 0 and 'EXECUTION_NOT_AUTHORIZED' in result.stderr
    assert not output.exists() and not claim.exists()


def test_unbound_approval_refused_before_manifest_or_gpu(tmp_path):
    path = tmp_path / 'invalid.json'
    path.write_text(json.dumps({'experiment': g.EXPERIMENT, 'decision': 'AUTHORIZE_ONE_GPU_CAMPAIGN'}))
    # Missing manifest before freeze is itself a refusal; after freeze all
    # explicit limits/source binding must also match. No GPU work is possible.
    with pytest.raises((PermissionError, FileNotFoundError)):
        g.verify_approval(path)


@pytest.mark.parametrize('field,value', [('budget_s', 300), ('work_s', 280), ('cleanup_s', 288),
    ('execution_manifest_sha256', 'wrong'), ('max_campaigns', 2), ('owner_instruction', '')])
def test_postmanifest_approval_rejects_wrong_binding_or_limits(tmp_path, monkeypatch, field, value):
    # Synthetic CPU-only files, not a canonical owner-authorization record.
    design = tmp_path / 'synthetic_design'; design.mkdir()
    (design / 'EXECUTION_MANIFEST.json').write_text('{}')
    approval = dict(experiment=g.EXPERIMENT, decision='AUTHORIZE_ONE_GPU_CAMPAIGN',
        execution_manifest_sha256=g.base.sha(design / 'EXECUTION_MANIFEST.json'),
        max_campaigns=1, budget_s=600, work_s=570, cleanup_s=590,
        max_additional_allocated_bytes=536870912, min_cuda_free_bytes=1073741824,
        owner_instruction='CPU_TEST_ONLY_NOT_REAL_AUTHORIZATION')
    approval[field] = value
    p = tmp_path / 'synthetic_approval.json'; p.write_text(json.dumps(approval))
    monkeypatch.setattr(g, 'DESIGN', design)
    with pytest.raises(PermissionError, match='binding/limits mismatch'):
        g.verify_approval(p)
    assert not (g.RESULT / 'CAMPAIGN_CLAIM.json').exists()


def test_actual600_deadlines_and_all_owned_cleanup590(tmp_path):
    origin = time.monotonic()-.2
    s = g.Supervisor(tmp_path / 'deadlines', campaign_started=origin)
    try:
        assert abs(s.work_end-(origin+570)) < .02
        assert abs(s.cleanup_end-(origin+590)) < .02
        assert s.final_end <= s.cleanup_end-.099
        assert s.hard_end < origin+600
        assert not s.worker_started
    finally:
        s.finish()


@pytest.mark.parametrize('other', ['', '?? unrelated.txt\0', ' M tools/foundation_fp32_backward005.py\0',
                                  '?? results/foundation_fp32_backward_005/run001/unowned.json\0'])
def test_git_preflight_allows_only_two_owned_watchdog_logs(monkeypatch, other):
    out = g.RESULT / 'run001'
    records = ''.join('?? '+str((out / name).relative_to(g.ROOT))+'\0' for name in ('parent.jsonl', 'HARD_DEADLINE.jsonl'))
    monkeypatch.setattr(g.subprocess, 'check_output', lambda *a, **k: (records+other).encode())
    if other:
        with pytest.raises(RuntimeError, match='Clean frozen Git required'):
            g.require_clean_frozen_git(out)
    else:
        assert len(g.require_clean_frozen_git(out)) == 2


def test_timer_covers_expensive_preworker_checks(tmp_path):
    origin = time.monotonic()
    s = g.Supervisor(tmp_path / 'prefix', budget=.9, work=.15, cleanup=.7)
    try:
        with pytest.raises(TimeoutError):
            time.sleep(2)  # Stand-in for blocked hashing before execute().
        assert not s.worker_started and not s.owned
    finally:
        s.finish()
    assert time.monotonic()-origin < .9


def passing_worker():
    return dict(FP32_GATE='GO', CUDA_INTAKE='PASS', FP32_BACKWARD='PASS', GRADIENTS='PASS',
                MEMORY='PASS', STEADY_TIMING='PASS', LOGGER_INTEGRATION='PASS')


def complete_events():
    return ([dict(stage='cuda_intake_verified')]+[dict(stage='gradient_pass') for _ in range(4)]+
            [dict(stage='allocator_bytes', where='final_observation')])


def test_reconcile_uses600_not_inherited300():
    status = g.reconcile(passing_worker(), complete_events(), None, 450, [], [])
    assert status['FP32_GATE'] == 'GO' and status['SUPERVISOR'] == 'PASS'
    assert status['OVERALL_PRIMITIVE_GATE'] == 'PARTIAL' and status['BF16'] == 'NOT_TESTED'
    assert g.reconcile(passing_worker(), complete_events(), None, 600, [], [])['FP32_GATE'] == 'PARTIAL'
    assert g.reconcile(passing_worker(), [], None, 450, [], [])['MEMORY'] == 'PARTIAL'
    failed = passing_worker(); failed['GRADIENTS'] = 'FAIL'
    assert g.reconcile(failed, complete_events(), {'type': 'TimeoutError'}, 599, [], [])['FP32_GATE'] == 'NO-GO'


def test_failure_traceback_streams_no_retry_owned_only(tmp_path):
    unrelated = subprocess.Popen(py('import time;time.sleep(10)'), start_new_session=True)
    s = g.Supervisor(tmp_path / 'failed', budget=2, work=1, cleanup=1.6)
    try:
        with pytest.raises(RuntimeError, match='worker exit 1'):
            s.execute(py('print("OWNED_STDOUT",flush=True);raise ValueError("PRIMARY_WITNESS")'), 'worker', worker=True)
        assert not s.owned and not s.cleanup_errors and unrelated.poll() is None
        assert 'PRIMARY_WITNESS' in (s.output / '001_worker.stderr').read_text()
        assert 'OWNED_STDOUT' in (s.output / '001_worker.stdout').read_text()
        first = dict(s.first_error)
        with pytest.raises(RuntimeError, match='No calls after first failure'):
            s.execute(py('pass'), 'worker', worker=True)
        assert s.counter == 1 and s.first_error == first
    finally:
        s.finish(); os.killpg(unrelated.pid, signal.SIGKILL); unrelated.wait()


def test_pending_alarm_registry_retirement(tmp_path, monkeypatch):
    s = g.Supervisor(tmp_path / 'pending', budget=2, work=1, cleanup=1.6)
    wait, kill, killpg = os.waitpid, os.kill, os.killpg
    reaped = []
    def pending(pid, flags):
        got, status = wait(pid, flags)
        if got:
            reaped.append(got); kill(os.getpid(), signal.SIGALRM); time.sleep(.02)
        return got, status
    def checked_kill(pid, sig):
        assert pid not in reaped
        return kill(pid, sig)
    def checked_killpg(pid, sig):
        assert pid not in reaped
        return killpg(pid, sig)
    monkeypatch.setattr(os, 'waitpid', pending)
    monkeypatch.setattr(os, 'kill', checked_kill)
    monkeypatch.setattr(os, 'killpg', checked_killpg)
    try:
        s.execute(py('pass'), 'worker', worker=True)
        assert reaped and not s.owned and s.cleanup_errors
    finally:
        s.finish()


def test_multithread_parent_refused(tmp_path):
    done = threading.Event(); ready = threading.Event()
    t = threading.Thread(target=lambda: (ready.set(), done.wait())); t.start(); ready.wait()
    try:
        with pytest.raises(RuntimeError, match='SINGLE_THREAD_REQUIRED'):
            g.Supervisor(tmp_path / 'refused')
        assert not (tmp_path / 'refused').exists()
    finally:
        done.set(); t.join()


def test_optional_telemetry_cannot_start_after_cleanup(tmp_path):
    s = g.Supervisor(tmp_path / 'late', budget=1, work=.1, cleanup=.25)
    try:
        # Request cannot fit its timeout before owned cleanup. Must not spawn SMI.
        result = s.telemetry('unused', 'late', timeout=.3)
        assert result['status'] == 'SKIPPED_NO_BUDGET' and s.counter == 0
    finally:
        s.finish()


@pytest.mark.parametrize('fault', ['finish_log', 'invalid_summary', 'save_watchdog', 'save_summary'])
def test_actual_finalizer_logging_fault_is_explicit_no_go(tmp_path, monkeypatch, fault):
    s = g.Supervisor(tmp_path / fault, budget=2, work=1, cleanup=1.6)
    if fault == 'finish_log':
        original = s.log
        def badlog(event, **kw):
            if event == 'finish':
                raise g.legacy.JournalFailure('injected finish logging failure')
            return original(event, **kw)
        monkeypatch.setattr(s, 'log', badlog)
    elif fault == 'invalid_summary':
        (s.output / 'WORKER_SUMMARY.json').write_text('{invalid')
    else:
        original = g.legacy.snapshot
        def badsave(path, data):
            if Path(path).name == ('WATCHDOG.json' if fault == 'save_watchdog' else 'SUMMARY.json'):
                raise g.legacy.JournalFailure('injected snapshot serialization failure')
            return original(path, data)
        monkeypatch.setattr(g.legacy, 'snapshot', badsave)
    try:
        result = g.finalize(s, s.output, s.started)
        assert result['LOGGER_INTEGRATION'] == 'HARNESS_LOGGING_FAIL' and result['FP32_GATE'] == 'NO-GO'
        assert result['parent_first_error'] and result['finalization_failures']
        assert not s.owned and signal.getitimer(signal.ITIMER_REAL)[0] > 0
        assert 'FINALIZATION_FAILURE' in (s.output / 'HARD_DEADLINE.jsonl').read_text()
        if fault != 'save_summary':
            saved = json.loads((s.output / 'SUMMARY.json').read_text())
            assert saved['LOGGER_INTEGRATION'] == 'HARNESS_LOGGING_FAIL' and saved['FP32_GATE'] == 'NO-GO'
        else:
            assert not (s.output / 'SUMMARY.json').exists()
            assert 'save_SUMMARY.json' in (s.output / 'HARD_DEADLINE.jsonl').read_text()
    finally:
        g.settle_or_terminal(s); s.restore()


def test_failed_cleanup_terminal_guard_never_normal_exit_or_foreign_signal(tmp_path):
    unrelated = subprocess.Popen(py('import time;time.sleep(10)'), start_new_session=True)
    out = tmp_path / 'terminal'
    code = f'''from pathlib import Path
import time
from tools import foundation_fp32_backward005 as g
s=g.Supervisor(Path({str(out)!r}),budget=.9,work=.2,cleanup=.5)
def fail_cleanup(*a,**k):raise TimeoutError('injected unsettled cleanup')
s.cleanup_pid=fail_cleanup
try:s.execute([{sys.executable!r},'-c','import time;time.sleep(10)'],'worker',worker=True)
except BaseException as error:s.fail(error)
g.finalize(s,s.output,s.started)
raise AssertionError('must not normally return with owned identities')
'''
    began = time.monotonic()
    try:
        result = subprocess.run(py(code), cwd=g.ROOT, capture_output=True, text=True, timeout=4)
        assert result.returncode == 124, result.stdout+result.stderr
        assert time.monotonic()-began < 2 and unrelated.poll() is None
        emergency = (out / 'HARD_DEADLINE.jsonl').read_text()
        assert 'OWNED_UNSETTLED_TERMINAL' in emergency and 'HARD_DEADLINE' in emergency
        spawned = [json.loads(x) for x in (out / 'parent.jsonl').read_text().splitlines() if json.loads(x)['event'] == 'spawn']
        assert len(spawned) == 1
        stat = Path('/proc') / str(spawned[0]['pid']) / 'stat'
        assert not stat.exists() or stat.read_text().rsplit(')', 1)[1].split()[0] in ('Z', 'X')
    finally:
        os.killpg(unrelated.pid, signal.SIGKILL); unrelated.wait()
