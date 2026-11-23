"""CPU-only actual005 entrypoint. Keep separate from fork/supervisor pytest."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest
from tools import foundation_fp32_backward005 as g


def integration(output, fault=None):
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1'}
    cmd = [sys.executable, '-B', '-m', 'tools.foundation_fp32_cpu_integration005', str(output)]
    if fault:
        cmd += ['--fault', fault]
    return subprocess.run(cmd, cwd=g.ROOT, env=env, capture_output=True, text=True, timeout=90)


def test_actual005_fullworker_CPU_mock(tmp_path):
    import torch
    out = tmp_path / 'worker005'
    run = integration(out)
    assert run.returncode == 0, run.stdout+run.stderr
    status = json.loads((out / 'SUMMARY.json').read_text())
    assert status['execution_scope'] == 'CPU_MOCK_NOT_GPU' and status['FP32_GATE'] == 'GO'
    assert status['LOGGER_INTEGRATION'] == 'PASS' and status['SUPERVISOR'] == 'PASS' and status['owned_remaining'] == []
    assert status['BF16'] == 'NOT_TESTED' and status['OVERALL_PRIMITIVE_GATE'] == 'PARTIAL'
    entry = json.loads((out / 'CPU005_ENTRYPOINT.json').read_text())
    assert entry['experiment'] == g.EXPERIMENT and entry['source_sha256'] == g.base.sha(Path(g.__file__))
    events = g.legacy.events_at(out)
    assert all(e['execution_scope'] == 'CPU_MOCK_NOT_GPU' for e in events)
    stages = [e['stage'] for e in events]
    assert stages.index('cuda_intake_verified') < stages.index('FLA_import') < stages.index('backward_begin')
    witnesses = [e for e in events if e['stage'] == 'witness']
    assert len(witnesses) == len({e['path'] for e in witnesses}) == 9
    for e in witnesses:
        assert hashlib.sha256((out / e['path']).read_bytes()).hexdigest() == e['sha256']
    passes = [e for e in events if e['stage'] == 'gradient_pass']
    assert [(e['case'], e['repeat']) for e in passes] == [(c, rep) for c in g.settings()['cases'] for rep in (0, 1)]
    for case in g.settings()['cases']:
        for repeat in (0, 1):
            tag = case+'/repeat'+str(repeat)
            grad = torch.load(out / 'witnesses' / tag / 'gradients.pt', map_location='cpu', weights_only=True)['gradients']
            assert len(grad) == 6 and all(torch.isfinite(t).all() and t.norm() > 0 for t in grad)
            for oracle in ('scan', 'triangular'):
                comps = [e for e in events if e['stage'] == 'comparison' and e['label'].startswith(tag+'/'+oracle+'/')]
                assert len(comps) == 8 and all(e['pass_'] for e in comps)
            norms = [e for e in events if e['stage'] == 'gradient_norm' and e['tag'] == tag]
            assert len(norms) == 12 and {e['name'] for e in norms} == set(g.base.NAMES)
            forward = next(i for i,e in enumerate(events) if e['stage']=='witness' and e['path']==f'witnesses/{tag}/forward.pt')
            backward = next(i for i,e in enumerate(events) if e['stage']=='backward_begin' and e['tag']==tag)
            assert forward < backward
    timing = [e for e in events if e['stage'] == 'timing']
    assert len(timing) == 4 and all(len(e['samples']) == 5 for e in timing)
    assert not (out / 'HARD_DEADLINE.jsonl').read_text() and not torch.cuda.is_initialized()


@pytest.mark.parametrize('fault', ['save', 'journal'])
def test_logging_failure_stops_before_backward(tmp_path, fault):
    out = tmp_path / fault
    run = integration(out, fault)
    assert run.returncode == 2, run.stdout+run.stderr
    status = json.loads((out / 'SUMMARY.json').read_text())
    assert status['LOGGER_INTEGRATION'] == 'HARNESS_LOGGING_FAIL' and status['FP32_GATE'] == 'NO-GO'
    assert status['FP32_BACKWARD'] == status['GRADIENTS'] == 'NOT_TESTED'
    assert status['first_error']['phase'] == 'HARNESS_LOGGING' and status['owned_remaining'] == []
    assert not any(e['stage'] == 'backward_begin' for e in g.legacy.events_at(out))


def test_cache_identity_keys_and_exclusions():
    seed = g.verify_seed()
    assert seed['complete_groups'] == 67 and seed['autotune_records'] == 9 and len(seed['sha256']) == 545
    assert len(seed['rewritten_group_indices']) == 67
    original = Path(seed['source_cache'])
    for rel, h in seed['sha256'].items():
        if rel not in seed['rewritten_group_indices']:
            assert h == seed['source_file_sha256'][rel] == g.base.sha(original / rel)
    assert not set(seed['excluded_files']).intersection(seed['sha256'])
    assert not (g.RESULT / 'CAMPAIGN_CLAIM.json').exists()
