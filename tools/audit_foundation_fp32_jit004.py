"""Saved-file-only audit. No ML imports, GPU observations, JIT or cache writes.

Writes a NEW output directory only. Package sources/IR are read as text, never
executed. Invocation: python -B tools/audit_foundation_fp32_jit004.py --output NEW.
"""
from __future__ import annotations

import argparse
import base64
import collections
import csv
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEPS = Path('/home/eldos/.cache/genesis/foundation_kernel_003_deps')
OLD = ROOT / 'results/foundation_fp32_backward_003'
EXP = ROOT / 'experiments/FOUNDATION-FP32-BACKWARD-003'
HERE = ROOT / 'results/foundation_fp32_jit_cache_audit_004'
FLA = DEPS / 'fla-core'
TRITON = ROOT / '.venv/lib/python3.12/site-packages/triton'
LIVE = {'NOW.md', 'GENESIS_STATUS.md', 'research/research_log.md'}


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(mapping, base=ROOT):
    """No silent exclusions: callers name each exact manifest and root."""
    for name, digest in mapping.items():
        p = Path(name)
        require(not p.is_absolute() and '..' not in p.parts, 'Unsafe manifest member: ' + name)
        require(sha(base / p) == digest, 'Hash mismatch: ' + str(base / p))
    return len(mapping)


def child_refs(group_dir, children):
    require(len(children) == 7, 'Incomplete compiler group')
    for name, child in children.items():
        require(Path(name).name == name, 'Nonlocal child name')
        require(Path(child).is_absolute(), 'Nonabsolute compiler child')
        require(Path(child) == group_dir / name, 'Stale/foreign absolute child path')
        require(Path(child).resolve() == (group_dir / name).absolute(), 'Symlink child')
        require(Path(child).is_file(), 'Missing compiler child')


def events(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


def dependencies():
    old = read(ROOT / 'experiments/FOUNDATION-KERNEL-003/DEPENDENCY_CHECK.json')
    out = {'official_revision_inherited': old['official_git_revision'], 'packages': []}
    for directory, filename, digest in [
        ('fla-core', 'fla_core-0.6.0-py3-none-any.whl',
         'b0708b70e0b119cd58a0a5146ea56cb175cef6ed969d8ac60267e3e077ce3ebd'),
        ('einops', 'einops-0.8.2-py3-none-any.whl',
         '54058201ac7087911181bfec4af6091bb59380360f069276601256a76af08193'),
    ]:
        require(sha(DEPS / filename) == digest, 'Wheel changed')
        with zipfile.ZipFile(DEPS / filename) as archive:
            record = next(n for n in archive.namelist() if n.endswith('.dist-info/RECORD'))
            rows = list(csv.reader(io.StringIO(archive.read(record).decode())))
            for name, expected, size in rows:
                require(not Path(name).is_absolute() and '..' not in Path(name).parts, 'Wheel traversal')
                payload = archive.read(name)
                require((DEPS / directory / name).read_bytes() == payload, 'Extracted dependency drift')
                if expected:
                    algo, value = expected.split('=', 1)
                    actual = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).decode().rstrip('=')
                    require(algo == 'sha256' and value == actual and int(size) == len(payload), 'RECORD drift')
            actual = {str(p.relative_to(DEPS / directory)) for p in (DEPS / directory).rglob('*')
                      if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}
            require(actual == set(archive.namelist()), 'Unreviewed dependency files')
        out['packages'].append(dict(directory=directory, wheel_sha256=digest, record_entries=len(rows)))
    # Reading dist-info is NOT importing these packages or probing the device.
    out['versions_from_dist_info'] = {n: importlib.metadata.version(n) for n in ('torch', 'triton', 'numpy')}
    require(out['versions_from_dist_info'] == {'torch': '2.13.0', 'triton': '3.7.1', 'numpy': '2.5.4'}, 'Version drift')
    version_text = (ROOT / '.venv/lib/python3.12/site-packages/torch/version.py').read_text()
    require('2.13.0+cu130' in version_text, 'Torch build drift')
    out['torch_build_text'] = '2.13.0+cu130'
    out['upstream_focused_source_verification'] = verify(old['upstream_focused_byte_matches'], FLA)
    paths = [FLA / 'fla/ops/gated_delta_rule/chunk.py', FLA / 'fla/ops/gated_delta_rule/wy_fast.py',
             FLA / 'fla/ops/utils/cumsum.py', FLA / 'fla/ops/utils/cache.py', FLA / 'fla/utils/env.py',
             TRITON / 'runtime/autotuner.py', TRITON / 'runtime/cache.py', TRITON / 'compiler/compiler.py',
             ROOT / 'tools/foundation_fp32_backward001.py', ROOT / 'tools/foundation_fp32_backward003.py']
    out['static_source_sha256'] = {str(p): sha(p) for p in paths}
    # Validate inspected installed Triton/PyTorch text against their installed
    # RECORDs. This is integrity evidence, not an independent signed wheel pin.
    site = TRITON.parent
    out['installed_RECORD_checked'] = []
    for package, selected in [('triton', paths[5:8]),
                              ('torch', [site / 'torch/version.py'])]:
        record = next(site.glob(package + '-*.dist-info/RECORD'))
        entries = {row[0]: row[1] for row in csv.reader(io.StringIO(record.read_text()))}
        for p in selected:
            value = entries[str(p.relative_to(site))]
            expected = 'sha256=' + base64.urlsafe_b64encode(bytes.fromhex(sha(p))).decode().rstrip('=')
            require(value == expected, 'Installed RECORD source mismatch')
            out['installed_RECORD_checked'].append(str(p))
    return out


def resource_estimate(returns, a002):
    wy = [e['seconds'] for e in returns if e['kernel'] == 'prepare_wy_repr_bwd_kernel']
    cold = [e['seconds'] for e in returns if e['cache_status'] == 'COLD_MISS']
    others = [e['seconds'] for e in returns if e['cache_status'] == 'COLD_MISS'
              and e['kernel'] != 'prepare_wy_repr_bwd_kernel']
    require(len(wy) == 4 and len(others) == 7, 'Changed compilation observations')
    # No measured cold reverse-cumsum compile exists: these are explicit proxies.
    scenarios = {}
    for name, wy_unit, cumsum_unit, tuning, runtime, overhead, unknown in [
        ('optimistic', min(wy), min(others), 5, 5, 15, 0),
        ('evidence_based_conditional', statistics.median(wy), statistics.median(others), 20, 15, 30, 0),
        ('conservative_scenario_not_upper_bound', 2 * max(wy), max(others), 40, 30, 60, 120),
    ]:
        components = dict(two_WY_compilations=2 * wy_unit, four_reverse_cumsum_compilations=4 * cumsum_unit,
                          potential_retuning_s=tuning, correctness_oracles_final_memory_warmup_timing_s=runtime,
                          startup_cache_load_cleanup_s=overhead, unvisited_specialization_allowance_s=unknown)
        total = sum(components.values())
        scenarios[name] = dict(components_s=components, total_s=total, arithmetic_fits_300=total <= 300,
                               completed_compile_proxy_WY_s=wy_unit, cumsum_proxy_s=cumsum_unit)
    return dict(
        measured_WY_s=wy, measured_other_cold_s=others,
        completed003_total_s=sum(e['seconds'] for e in returns), cold003_s=sum(cold),
        inherited003_s=sum(e['seconds'] for e in returns if e['cache_status'] == 'INHERITED_DISK_HIT'),
        completed_A002_s=sum(e['seconds'] for e in a002),
        A002_outer_s=280.96, backward003_outer_s=281.18,
        A002_residual_NOT_pure_overhead_s=280.96-sum(e['seconds'] for e in a002),
        backward003_residual_NOT_pure_overhead_s=281.18-sum(e['seconds'] for e in returns),
        known_missing_candidate_lower_model=6, unvisited_upper_count=None,
        formula='2*cWY + 4*cReverseProxy + retuning + correctness/memory/timing + startup/cleanup + unknown allowance',
        scenario_assumptions='Same source/options/dtypes/strides and exact cache keys; no cache invalidation. '
        'WY uses observed min/median/2*max. Reverse cumsum uses other cold kernels min/median/max as UNVALIDATED proxies. '
        'All noncompiler and unknown allowances are planning choices, not measurements or confidence bounds.',
        scenarios=scenarios, fit_within_300='NOT_JUSTIFIED',
        memory=dict(payload=82944, workspace_adjoints=1114112, autotuner_L2_flush=268435456,
                    reserve=134217728, estimated_bytes=403850240, cap_bytes=536870912,
                    margin_bytes=133020672, min_CUDA_free_bytes=1073741824,
                    status='STATIC_FITS_ONLY; full backward lifetime peak remains unmeasured'),
        proposed_NOT_authorized=dict(wall_s=600, allocated_bytes=536870912, min_free_bytes=1073741824,
            rationale='Planning ceiling above the conservative scenario; not a guarantee. Same complete FP32 scope. '
            'Prospective deadlines, new supervisor/source review and explicit owner authorization still required.',
            execute=False),
    )


def audit():
    preservation = {}
    baseline = read(HERE / 'INPUT_STATE.json')
    preservation['current_frozen_tracked'] = verify(baseline['sha256'])
    # Live documents may grow, but the complete old content must survive verbatim.
    for name, digest in baseline['live_append_only'].items():
        original = subprocess.check_output(['git', 'show', baseline['base_commit'] + ':' + name], cwd=ROOT)
        require(hashlib.sha256(original).hexdigest() == digest, 'Live base mismatch')
        require(original in (ROOT / name).read_bytes(), 'Prior live text lost')
    manifests = [
        ('history003', EXP / 'PRESERVED_FILES.json', ROOT),
        ('source003', EXP / 'PRE_RUN_REVIEW.json', ROOT),
        ('raw003', OLD / 'RAW_SHA256.json', ROOT),
        ('rawA002', ROOT / 'results/foundation_kernel_003/A002/RAW_SHA256.json', ROOT),
        ('original_cache', ROOT / 'experiments/FOUNDATION-KERNEL-MISSING-001/CACHE_REVIEW.json', DEPS / 'triton_kernel003_a002_run001'),
        ('private001', ROOT / 'experiments/FOUNDATION-FP32-BACKWARD-001/CACHE_SEED.json', DEPS / 'triton_fp32_backward001_run001'),
        ('private002', EXP / 'PRESERVED_PRIVATE_002.json', DEPS / 'triton_fp32_backward002_run001'),
    ]
    for label, path, base in manifests:
        d = read(path)
        preservation[label] = verify(d['source_sha256'] if label == 'source003' else d['sha256'], base)
    inventory = read(OLD / 'POST_CACHE_INVENTORY.json')
    cache = Path(inventory['cache'])
    preservation['post_cache003'] = verify(inventory['sha256'], cache)
    current = {str(p.relative_to(cache)) for p in cache.rglob('*') if p.is_file()}
    require(current == set(inventory['sha256']), 'Added/removed cache files')
    seed = {g['hash'] for g in read(EXP / 'CACHE_SEED.json')['groups']}
    ev = events(OLD / 'run001/events.jsonl')
    returns = [e for e in ev if e['stage'] == 'compiler_return']
    by_hash = {e['hash']: e for e in returns}
    begins = [e for e in ev if e['stage'] == 'compiler_begin']
    require(len(begins) == len(returns) + 1, 'Unexpected unfinished compile count')
    matrix, ref_count = [], 0
    for g in inventory['complete_groups']:
        directory, name, h = g['directory'], g['name'], g['hash']
        gd = cache / directory
        meta = read(gd / (name + '.json'))
        require(meta['hash'] == h, 'Compiler metadata hash mismatch')
        require(base64.b32encode(bytes.fromhex(h)).decode().rstrip('=') == directory, 'Specialization directory mismatch')
        require(meta['target']['arch'] == 89 and meta['arch'] == 'sm89'
                and meta['triton_version'] == '3.7.1' and meta['TRITON_F32_DEFAULT'] == 'ieee', 'Backend metadata drift')
        children = read(gd / ('__grp__' + name + '.json'))['child_paths']
        child_refs(gd, children)
        ref_count += len(children)
        cubin = sha(gd / (name + '.cubin'))
        source = (gd / (name + '.source')).read_text()
        ttir = (gd / (name + '.ttir')).read_text()
        ir_paths = sorted(set(re.findall(r'"(/[^"\n]+\.py)"', source + ttir)))
        source_refs = {s: sha(s) if Path(s).is_file() else None for s in ir_paths}
        require(all(source_refs.values()), 'Missing compiler debug source')
        pointer_types = sorted(set(re.findall(r'!tt\.ptr<([^>,]+)', source)))
        require('f32' in pointer_types, 'Expected FP32 pointers absent')
        compile_return = by_hash.get(h)
        if compile_return:
            require(compile_return['kernel'] == name and compile_return['cubin_sha256'] == cubin, 'Return/binary mismatch')
        new = h not in seed
        require(not new or compile_return and compile_return['cache_status'] == 'COLD_MISS', 'New binary lacks return witness')
        libs = {p: sha(p) for _, p in meta.get('extern_libs', [])}
        matrix.append(dict(directory=directory, kernel=name, specialization_hash=h, new_from003=new,
            cubin_sha256=cubin, num_warps=meta['num_warps'], num_stages=meta['num_stages'],
            target=meta['target'], metadata=meta, pointer_types=pointer_types, source_references=source_refs,
            extern_lib_sha256=libs, file_sha256={n: sha(gd / n) for n in sorted(children)},
            compiler_return003=compile_return,
            provenance='EXACT_RETURN003' if compile_return else 'ARCHIVED_A002_SEED; no per-hash A002 return log',
            original_signature_and_constexpr='NOT_RETAINED; key cannot be inverted; inspect IR + frozen call + autotune key',
            original_source_kind='MLIR, not Python', dynamic_T=bool(re.search(r'%T:\s*i32', source)),
            lowered_signature=next((line.strip() for line in source.splitlines() if 'tt.func public' in line), None),
            folded_IR_constants=[line.strip() for line in source.splitlines() if 'arith.constant' in line],
            actual_final_runtime_launch='NOT_LOGGED; compiler return is not launch proof',
            scalar_cumsum_reverse_IR=bool(re.search(r'reverse\s*=\s*true', ttir)) if name == 'chunk_local_cumsum_scalar_kernel' else None))
    require(len(matrix) == 67 and sum(r['new_from003'] for r in matrix) == 11, 'Group count drift')
    require(len(seed) == 56, 'Seed count drift')
    require(all(not r['scalar_cumsum_reverse_IR'] for r in matrix if r['kernel'] == 'chunk_local_cumsum_scalar_kernel'), 'Unexpected reverse cache')
    autotunes = []
    for rel in inventory['autotune']:
        d = read(cache / rel)
        chosen = min(d['configs_timings'], key=lambda pair: pair[1])
        autotunes.append(dict(path=rel, sha256=sha(cache / rel), key=d['key'],
                              configs_timings=d['configs_timings'], candidate_count=len(d['configs_timings']),
                              minimum_config=chosen[0], minimum_timings=chosen[1],
                              provenance='Persisted tuning result; reuse conditional on complete cache key; no final launch trace'))
    require(not any('prepare_wy_repr_bwd_kernel' in a['path'] for a in autotunes), 'Unexpected completed WY tuning')
    a002 = [e for e in events(ROOT / 'results/foundation_kernel_003/A002/run001/events.jsonl') if e['stage'] == 'compiler_end']
    pending = dict(compiler_begin=begins[-1], direct_kernel_identity='NOT_LOGGED',
        inferred_kernel='prepare_wy_repr_bwd_kernel', inference='Source/order and partial directory, not a logged argument identity',
        partial_directory='O7KN2P4T65P7G7MIKLM4Q2Q4PK6BBE2JQSFKWVSEPSZOZFWM4GVQ',
        measured_warps=4, inferred_num_stages=3, num_stages_status='ORDER_INFERENCE_ONLY',
        files=inventory['excluded_files'], reusable_binary=False,
        timing='Right-censored call; about6.1s until work cutoff, not measured completion cost. '
               'No credit subtracted for partial IR in next full compile estimate.')
    partial = cache / pending['partial_directory']
    require({p.suffix for p in partial.iterdir()} == {'.source', '.ttir', '.ttgir'}, 'Changed partial group')
    partial_ir = (partial / 'prepare_wy_repr_bwd_kernel.ttgir').read_text()
    require('"ttg.num-warps" = 4' in partial_ir and 'cuda:89' in partial_ir, 'Partial target/warps mismatch')
    pending['file_sha256'] = {p.name: sha(p) for p in sorted(partial.iterdir())}
    pending['incomplete_group_count'] = 1
    remaining = [
        dict(stage='WY bwd (warps4,stages3)', state='INCOMPLETE_INFERRED', binaries=0, tuning='WY six configs incomplete', cost='WY analogues only'),
        dict(stage='WY bwd (warps4,stages4)', state='UNVISITED_EXPECTED', binaries=0, tuning='WY six configs incomplete', cost='WY analogues only'),
        dict(stage='Reverse scalar cumsum warps1/2/4/8', state='UNVISITED_EXPECTED', binaries=0, candidates=4,
             tuning='new REVERSE=True autotune key', cost='No exact measured cold analogue'),
        dict(stage='Torch dk.add_, dg.add_ and autograd objective/dispatch', state='UNVISITED_OR_UNINSTRUMENTED',
             binaries=None, tuning='Unknown/implementation-dependent', cost='Not isolated'),
        dict(stage='Six grads x two CPU oracles x two repeats x two beta regimes', state='UNVISITED',
             binaries=None, tuning='Usually same tensor specialization across values; not proven before runtime', cost='Not measured'),
        dict(stage='Final lifetime memory CUDA/allocator guards', state='UNVISITED', binaries=None, tuning='None expected', cost='Not measured'),
        dict(stage='Two warmup + five samples x two operations x two regimes', state='UNVISITED', binaries=None,
             tuning='no_grad vs gradient flags/strides may introduce keys; must trace', cost='Not measured'),
    ]
    deps = dependencies()
    require(not any(n == 'torch' or n.startswith(('torch.', 'triton', 'fla.', 'numpy')) for n in sys.modules), 'Forbidden ML import')
    return dict(status='GO_DESIGN_ONLY', GPU_executed=False, backward_GPU_pass=False,
        base_commit=baseline['base_commit'], preservation=preservation, dependencies=deps,
        complete_groups=len(matrix), new_groups=sum(r['new_from003'] for r in matrix), absolute_child_refs=ref_count,
        kernel_counts=dict(collections.Counter(r['kernel'] for r in matrix)), cache_matrix=matrix,
        autotune_matrix=autotunes, pending_call=pending, remaining=remaining,
        resource=resource_estimate(returns, a002), protected_cache_sha256=inventory['sha256'],
        events_sha256=sha(OLD / 'run001/events.jsonl'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.absolute()
    require(output.is_relative_to(HERE), 'Output must be a NEW child of this audit result directory')
    require(not output.exists(), 'Never overwrite an audit result')
    result = audit()
    output.mkdir(parents=True, exist_ok=False)
    for name, data in [('AUDIT.json', result), ('RESOURCE_ESTIMATE.json', result['resource']),
                       ('CACHE_MATRIX.json', result['cache_matrix']), ('AUTOTUNE_MATRIX.json', result['autotune_matrix']),
                       ('REMAINING_PATH.json', result['remaining'])]:
        (output / name).write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
    fields = ['directory', 'kernel', 'specialization_hash', 'new_from003', 'cubin_sha256', 'num_warps', 'num_stages', 'provenance']
    with (output / 'CACHE_MATRIX.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(result['cache_matrix'])
    manifest = {p.name: sha(p) for p in sorted(output.iterdir()) if p.is_file()}
    (output / 'SHA256.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: result[k] for k in ('status', 'GPU_executed', 'complete_groups', 'new_groups', 'absolute_child_refs', 'preservation')}, indent=2))


if __name__ == '__main__':
    main()
