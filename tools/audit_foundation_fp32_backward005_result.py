"""Post-freeze CPU audit of run001. Never executes the GPU campaign.

Replay: CUDA_VISIBLE_DEVICES='' .venv/bin/python -B tools/audit_foundation_fp32_backward005_result.py
Only saved tensors and the two local mathematical references are used.
"""
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
DESIGN = ROOT / 'experiments/FOUNDATION-FP32-BACKWARD-005'
RUN = ROOT / 'results/foundation_fp32_backward_005/run001'
NAMES = ('q', 'k', 'v', 'log_alpha', 'beta', 'initial_state')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def compare(actual, expected, tolerance, relative_limit=None):
    import torch
    assert actual.shape == expected.shape, 'Shape mismatch'
    assert actual.dtype == torch.float32, 'Not FP32 GPU witness'
    a, e = actual.double(), expected.detach().double()
    assert torch.isfinite(a).all() and torch.isfinite(e).all(), 'Nonfinite tensor'
    diff = (a - e).abs()
    ratio = float((diff / (tolerance['atol'] + tolerance['rtol'] * e.abs())).max())
    relative = float((a - e).norm() / e.norm().clamp_min(1e-30))
    assert ratio <= 1, ('Elementwise tolerance failure', ratio)
    assert relative_limit is None or relative <= relative_limit, ('Relative L2 failure', relative)
    return dict(max_abs=float(diff.max()), max_tolerance_ratio=ratio, relative_l2=relative)


def audit():
    import torch
    from genesis.foundation_gdn import scan, triangular_chunk
    torch.set_num_threads(2)
    cfg = read(DESIGN / 'CONFIG.json')
    manifest = read(DESIGN / 'EXECUTION_MANIFEST.json')
    assert sha(DESIGN / 'EXECUTION_MANIFEST.json') == '1d86253a336d2230ce85f94b1335100ea85a512c1e80ec5c878335d31c209320'
    integrity = {}
    for name in ('SOURCE_SHA256.json', 'PRESERVED_FILES.json', 'CPU_EVIDENCE_SHA256.json'):
        mapping = read(DESIGN / name)['sha256']
        assert all(sha(ROOT / p) == h for p, h in mapping.items()), name
        integrity[name] = len(mapping)
    raw = read(RUN / 'RAW_SHA256.json')['sha256']
    assert all(sha(ROOT / p) == h for p, h in raw.items()), 'Raw evidence modified'
    events = [json.loads(s) for s in (RUN / 'events.jsonl').read_text().splitlines()]
    by = lambda stage: [x for x in events if x['stage'] == stage]
    assert not by('error') and not by('compiler_error')
    assert len({x['pid'] for x in events}) == 1
    assert all(x['source'] == 'worker' for x in events)
    assert all(a['monotonic_ns'] <= b['monotonic_ns'] for a, b in zip(events, events[1:]))
    witnesses = by('witness')
    assert len(witnesses) == len({x['path'] for x in witnesses}) == 9
    assert all(sha(RUN / x['path']) == x['sha256'] for x in witnesses)
    assert {str(p.relative_to(RUN)) for p in (RUN / 'witnesses').rglob('*.pt')} == {x['path'] for x in witnesses}
    checks, repeat_checks, oracle_checks = [], [], []
    norm_rows = []
    objective = lambda o, s: o.square().mean() + s.square().mean()
    for case in cfg['cases']:
        fixture = ROOT / 'experiments/FOUNDATION-KERNEL-003/preflight' / (case + '.pt')
        data = torch.load(fixture, map_location='cpu', weights_only=True)
        xs = [x.double().requires_grad_(True) for x in data['inputs']]
        assert [tuple(x.shape) for x in xs] == [(1,64,2,32)] * 3 + [(1,64,2)] * 2 + [(1,2,32,32)]
        refs = {}
        for label, fn in [('scan', scan), ('triangular', triangular_chunk)]:
            o, s = fn(*xs)
            grads = torch.autograd.grad(objective(o, s), xs)
            refs[label] = (o.detach(), s.detach(), grads)
        for i, (a, b) in enumerate(zip((*refs['scan'][:2], *refs['scan'][2]), (*refs['triangular'][:2], *refs['triangular'][2]))):
            assert torch.allclose(a, b, atol=1e-10, rtol=1e-8)
            oracle_checks.append(dict(case=case, tensor_index=i, max_abs=float((a-b).abs().max())))
        previous = None
        for repeat in range(2):
            directory = RUN / 'witnesses' / case / ('repeat' + str(repeat))
            f = torch.load(directory / 'forward.pt', map_location='cpu', weights_only=True)
            gs = torch.load(directory / 'gradients.pt', map_location='cpu', weights_only=True)['gradients']
            assert len(gs) == 6
            for oracle, (o, s, expected) in refs.items():
                for name, actual, target in [('output', f['output'], o), ('state', f['state'], s)]:
                    checks.append(dict(case=case, repeat=repeat, oracle=oracle, tensor=name,
                                       **compare(actual, target, cfg['tolerances']['fp32']['chunk'])))
                for name, g, target in zip(NAMES, gs, expected):
                    assert g.norm() > 0, 'Zero gradient'
                    checks.append(dict(case=case, repeat=repeat, oracle=oracle, tensor=name,
                        **compare(g, target, cfg['tolerances']['fp32']['gradient'], cfg['gradient_relative_l2_limit']['fp32'])))
            norm_rows.extend(dict(case=case, repeat=repeat, tensor=n, norm=float(g.double().norm())) for n,g in zip(NAMES,gs))
            if previous is not None:
                for name, g, old in zip(NAMES, gs, previous):
                    repeat_checks.append(dict(case=case, tensor=name, bitwise_equal=torch.equal(g,old),
                        **compare(g, old, cfg['tolerances']['fp32']['gradient'], cfg['gradient_relative_l2_limit']['fp32'])))
            previous = gs
    assert len(checks) == 64 and len(repeat_checks) == 12 and len(norm_rows) == 24
    assert len(by('comparison')) == 76 and len(by('gradient_norm')) == 48
    for x in by('comparison'):
        assert x['pass_'] and x['finite'] and x['max_tolerance_ratio'] <= 1
    parent = [json.loads(s) for s in (RUN / 'parent.jsonl').read_text().splitlines()]
    summary, watch = read(RUN/'SUMMARY.json'), read(RUN/'WATCHDOG.json')
    launch = read(RUN/'execution/LAUNCH_EXIT.json')
    assert launch['exit_code'] == 0 and launch['retry'] is False
    assert launch['outer_wall_s'] <= cfg['budget_s'] and watch['whole_elapsed_s'] <= cfg['budget_s']
    assert watch['owned_remaining'] == [] and watch['cleanup_errors'] == [] and watch['first_error'] is None
    assert summary['parent_first_error'] is None and summary['FP32_GATE'] == 'GO'
    assert not (RUN/'HARD_DEADLINE.jsonl').read_text()
    workers = [x for x in parent if x['event']=='spawn' and x.get('name')=='worker']
    assert len(workers) == 1
    start = next(x['campaign_started'] for x in parent if 'campaign_started' in x)
    finishes = [x['monotonic']-start for x in parent if x['event']=='cleanup_settled']
    assert finishes and max(finishes) <= cfg['cleanup_s']
    assert (max(x['monotonic_ns'] for x in events)/1e9-start) <= cfg['work_s']
    claim = read(ROOT/'results/foundation_fp32_backward_005/CAMPAIGN_CLAIM.json')
    pointer = read(RUN/'execution/AUTHORIZATION_POINTER.json')
    assert claim['authorization_sha256'] == pointer['sha256']
    assert claim['git_commit'] == '32c84aceb2f8082694681141ea56608309d94870'
    alloc, free = by('allocator_bytes'), by('cuda_bytes')
    peak = max(x['peak_allocated']-x['baseline'] for x in alloc)
    assert peak <= cfg['max_additional_allocated_bytes']
    assert min(x['free_bytes'] for x in free) >= cfg['min_cuda_free_bytes']
    native = by('device')[0]
    assert native['capability'] == [8,9] and native['uuid'] == manifest['backend']['expected_uuid'].removeprefix('GPU-')
    final = by('native_final')[0]['queries']
    for phase in (native['native'], final):
        for api in ('driver', 'runtime'):
            assert phase[api]['memory_status'] == 0 and phase[api]['free_bytes'] >= cfg['min_cuda_free_bytes']
    seed = read(DESIGN/'CACHE_SEED.json')
    cache = Path(seed['private_cache'])
    assert all(sha(cache/p)==h for p,h in seed['sha256'].items())
    assert all(sha(Path(seed['source_cache'])/p)==h for p,h in seed['source_file_sha256'].items())
    old003 = read(ROOT/'results/foundation_fp32_backward_003/POST_CACHE_INVENTORY.json')
    assert all(sha(Path(seed['source_cache'])/p)==h for p,h in old003['sha256'].items())
    compiles = by('compiler_return')
    assert len(compiles) == len(by('compiler_begin')) == 19
    eligible = {x['hash']:x for x in seed['groups']}
    for x in compiles:
        if x['cache_status']=='INHERITED_DISK_HIT':
            g=eligible[x['hash']]
            assert seed['sha256'][g['directory']+'/'+g['name']+'.cubin'] == x['cubin_sha256']
        else:
            binaries = list(cache.glob('*/'+x['kernel']+'.cubin'))
            assert any(sha(p)==x['cubin_sha256'] for p in binaries), 'Compiler binary absent'
        metadata = [read(p) for p in cache.glob('*/'+x['kernel']+'.json')
                    if not p.name.startswith('__grp__')]
        exact = [m for m in metadata if m.get('hash') == x['hash']]
        assert len(exact) == 1 and exact[0]['target']['arch'] == 89
        assert exact[0]['triton_version'] == '3.7.1'
    timings = by('timing')
    saved = torch.load(RUN/'witnesses/timings.pt', map_location='cpu', weights_only=True)['timings']
    assert len(timings) == len(saved) == 4
    timing_rows = []
    for t,s in zip(timings,saved):
        assert all(t[k]==s[k] for k in ('case','operation','samples'))
        assert len(t['samples'])==5 and all(x['gpu_ms']>0 and x['wall_s']>0 for x in t['samples'])
        timing_rows.append(dict(case=t['case'],operation=t['operation'],samples=t['samples'],
            median_gpu_ms=statistics.median(x['gpu_ms'] for x in t['samples']),
            min_gpu_ms=min(x['gpu_ms'] for x in t['samples']),max_gpu_ms=max(x['gpu_ms'] for x in t['samples']),
            median_wall_ms=statistics.median(x['wall_s']*1000 for x in t['samples'])))
    assert not torch.cuda.is_initialized() and 'fla' not in sys.modules and 'triton' not in sys.modules
    return dict(audit='PASS',scope='CPU-only post-freeze recomputation; no replay',raw_sha256=sha(RUN/'RAW_SHA256.json'),
        integrity=integrity,worker_count=1,witnesses=9,numerical_checks=checks,repeat_checks=repeat_checks,
        independent_oracle_agreement=oracle_checks,gradient_norms=norm_rows,
        lifetime_peak_additional_allocated_bytes=peak,peak_reserved_bytes=max(x['peak_reserved'] for x in alloc),
        minimum_observed_cuda_free_bytes=min(x['free_bytes'] for x in free),native_intake=native,native_final=final,
        outer_wall_s=launch['outer_wall_s'],whole_elapsed_s=watch['whole_elapsed_s'],cleanup_last_s=max(finishes),
        compiler_calls=compiles,compiler_call_sum_s=sum(x['seconds'] for x in compiles),timings=timing_rows,
        FP32_GATE='PASS',OVERALL_PRIMITIVE_GATE='PARTIAL',BF16='NOT_TESTED',cuda_initialized=False)


if __name__ == '__main__':
    print(json.dumps(audit(),indent=2))
