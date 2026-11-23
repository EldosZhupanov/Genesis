"""Saved CPU preparation/cache/source audit, no GPU or ML imports."""
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from tools import foundation_fp32_backward005 as gate


def audit():
    cfg = gate.settings()
    prior = gate.cache_audit.audit()
    expected = gate.base.read(ROOT / 'results/foundation_fp32_jit_cache_audit_004/run002/AUDIT.json')
    if prior != expected:
        raise ValueError('Historical004/source/cache provenance changed')
    preserved = gate.base.read(gate.DESIGN / 'PRESERVED_FILES.json')
    count = gate.cache_audit.verify(preserved['sha256'])
    seed = gate.verify_seed()
    source = Path(seed['source_cache'])
    for rel, oldhash in seed['source_file_sha256'].items():
        if gate.base.sha(source / rel) != oldhash:
            raise ValueError('Original cache changed')
        if rel not in seed['rewritten_group_indices'] and seed['sha256'][rel] != oldhash:
            raise ValueError('Non-index seed bytes changed')
    if set(seed['sha256']).intersection(seed['excluded_files']):
        raise ValueError('Incomplete seed')
    path = gate.RESULT / 'preparation/CPU_FULL_WORKER_003'
    entry = gate.base.read(path / 'CPU005_ENTRYPOINT.json')
    if entry['source_sha256'] != gate.base.sha(Path(gate.__file__)):
        raise ValueError('CPU integration entrypoint predates frozen runtime')
    events = gate.legacy.events_at(path)
    status = gate.base.read(path / 'SUMMARY.json')
    if status['execution_scope'] != 'CPU_MOCK_NOT_GPU' or status['FP32_GATE'] != 'GO':
        raise ValueError('CPU integration incomplete')
    if not events or any(e.get('execution_scope') != 'CPU_MOCK_NOT_GPU' for e in events):
        raise ValueError('CPU/GPU evidence mixed')
    witness = [e for e in events if e['stage'] == 'witness']
    if len(witness) != 9:
        raise ValueError('CPU witness count')
    for e in witness:
        p = path / e['path']
        if not p.resolve().is_relative_to((path / 'witnesses').resolve()) or gate.base.sha(p) != e['sha256']:
            raise ValueError('CPU witness integrity')
    passes = [e for e in events if e['stage'] == 'gradient_pass']
    if [(e['case'], e['repeat']) for e in passes] != [(case, rep) for case in cfg['cases'] for rep in (0, 1)]:
        raise ValueError('CPU regime/repeat order')
    comparisons = [e for e in events if e['stage'] == 'comparison']
    if len(comparisons) != 76 or not all(e['pass_'] for e in comparisons):
        raise ValueError('CPU oracle/repeat comparisons incomplete')
    if len([e for e in events if e['stage'] == 'gradient_norm']) != 48:
        raise ValueError('CPU six-gradient coverage')
    timings = [e for e in events if e['stage'] == 'timing']
    if len(timings) != 4 or any(len(e['samples']) != 5 for e in timings):
        raise ValueError('CPU timing serialization incomplete')
    if status['owned_remaining'] or (gate.RESULT / 'CAMPAIGN_CLAIM.json').exists() or (gate.RESULT / 'run001').exists():
        raise ValueError('Unexpected GPU claim/output or CPU owned process')
    return dict(status='CPU_PREPARATION_AUDIT_PASS', execution_authorized=False, GPU_executed=False,
        preserved_files=count, original003_cache_files=549, private005_files=len(seed['sha256']),
        complete_groups=67, autotune_records=9, absolute_child_refs=469, rewritten_indices=67,
        fullworker=dict(scope='CPU_MOCK_NOT_GPU', witnesses=len(witness), gradient_passes=len(passes),
                        comparisons=len(comparisons), gradient_norm_events=48, timing_cells=4, timing_samples_each=5,
                        owned_remaining=status['owned_remaining']),
        old_history_and_cache=prior['preservation'], dependencies=prior['dependencies'])


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2))
