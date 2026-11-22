"""CPU-only missing-stages design audit. NO GPU execution entrypoint.

No Torch/FLA/Triton import at module import time; no cache writes.
The full matrix failed prospective runtime feasibility review.
"""
from __future__ import annotations
import argparse
import importlib.metadata
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from tools import foundation_kernel003_a002 as parent
from tools.foundation_kernel003 import DEPS,EXP,sha,verify_wheels,objective
DESIGN=ROOT/'experiments/FOUNDATION-KERNEL-MISSING-001'
OLD_CACHE=DEPS/'triton_kernel003_a002_run001'


def read(path):return json.loads(Path(path).read_text())


def settings():
    cfg=read(DESIGN/'CONFIG.json');original=parent.settings()
    for k in ('tolerances','gradient_relative_l2_limit','environment','expected_versions','expected_runtime_torch',
              'max_additional_allocated_bytes','min_cuda_free_bytes','budget_s','cooperative_s','external_query_timeout_s'):
        if cfg[k]!=original[k]:raise ValueError('Changed original contract: '+k)
    if cfg['execution_authorized'] is not False or cfg['design_status']!='GO_DESIGN_ONLY':
        raise ValueError('Resource-blocked design must not authorize execution')
    if max(x['estimated_allocated_bound_bytes'] for x in cfg['memory_estimates'])>cfg['max_additional_allocated_bytes']:
        raise MemoryError('Static memory estimate exceeds cap')
    if cfg['cases']!=[f'{dt}_T64_{regime}_nonzero' for dt in ('fp32','bf16') for regime in ('unit','negative')]:
        raise ValueError('Unexpected minimal case matrix')
    return cfg


def inspect_cache(cache=OLD_CACHE):
    """Read-only structural review; no cache binaries are imported or executed."""
    all_files={str(p.relative_to(cache)):sha(p) for p in sorted(cache.rglob('*')) if p.is_file()}
    groups=[];eligible=set()
    for path in sorted(cache.rglob('__grp__*.json')):
        data=read(path)['child_paths'];name=path.name[len('__grp__'):-len('.json')]
        names={name+s for s in ('.source','.ttir','.ttgir','.llir','.ptx','.cubin','.json')}
        if set(data)!=names:raise ValueError('Incomplete group: '+str(path))
        for n,p in data.items():
            if Path(p)!=path.parent/n or not Path(p).is_file():raise ValueError('Unsafe group child path')
        meta=read(path.parent/(name+'.json'))
        if meta['target']!={'backend':'cuda','arch':89,'warp_size':32} or meta['triton_version']!='3.7.1':
            raise ValueError('Cache target/version mismatch')
        cubin=(path.parent/(name+'.cubin')).read_bytes()
        if not cubin.startswith(b'\x7fELF'):raise ValueError('Not ELF cubin')
        ptx=(path.parent/(name+'.ptx')).read_text()
        if '.target sm_89' not in ptx:raise ValueError('Not SM89 PTX')
        names.add(path.name)
        eligible.update(str((path.parent/n).relative_to(cache)) for n in names)
        groups.append(dict(directory=path.parent.name,name=name,hash=meta['hash']))
    autotune=[]
    for p in sorted(cache.rglob('*.autotune.json')):
        data=read(p)
        if set(data)!={'key','configs_timings'} or not data['configs_timings']:raise ValueError('Autotune format')
        if not all(isinstance(x,list) and len(x)==2 for x in data['configs_timings']):raise ValueError('Autotune entries')
        eligible.add(str(p.relative_to(cache)));autotune.append(str(p.relative_to(cache)))
    return dict(cache=str(cache),sha256=all_files,complete_groups=groups,autotune=autotune,
                reusable_files=sorted(eligible),excluded_files=sorted(set(all_files)-eligible),
                versions={k:importlib.metadata.version(k) for k in ('torch','triton','numpy')},
                caveat='Complete binaries are eligible; unfinished source-only compilation is not. BF16 is cold. Autotune entries are performance hints, not correctness evidence.')


def verify_manifest(manifest,base=ROOT):
    for p,h in manifest.items():
        if sha(base/p)!=h:raise ValueError('Hash mismatch: '+p)


def cpu_preflight():
    cfg=settings();deps=verify_wheels()
    if deps['installed_versions']!=cfg['expected_versions']:raise ValueError('Versions changed')
    verify_manifest(read(DESIGN/'PRESERVED_FILES.json')['sha256'])
    cache=read(DESIGN/'CACHE_REVIEW.json');verify_manifest(cache['sha256'],OLD_CACHE)
    import torch
    from genesis.foundation_gdn import scan,triangular_chunk
    torch.set_num_threads(2)
    if str(torch.__version__)!=cfg['expected_runtime_torch']:raise ValueError('Torch runtime build changed')
    checks=[]
    for case in cfg['cases']:
        data=torch.load(EXP/'preflight'/(case+'.pt'),map_location='cpu',weights_only=True)
        xs=[x.double().requires_grad_(True) for x in data['inputs']]
        a,b=scan(*xs);c,d=triangular_chunk(*xs,chunk_size=16)
        ga=torch.autograd.grad(objective(a,b),xs);gb=torch.autograd.grad(objective(c,d),xs)
        assert torch.allclose(a,c,atol=1e-10,rtol=1e-9) and torch.allclose(b,d,atol=1e-10,rtol=1e-9)
        for x,y,z in zip(ga,gb,data['gradients']):
            assert torch.allclose(x,y,atol=1e-10,rtol=1e-8)
            assert torch.equal(x,z)
        checks.append(dict(case=case,gradient_max_abs=max((x-y).abs().max().item() for x,y in zip(ga,gb))))
    assert not torch.cuda.is_initialized()
    return dict(status='CPU_PREFLIGHT_PASS',dependencies=deps,cases=checks,cuda_initialized=False,
                cache_complete_groups=len(cache['complete_groups']),memory_estimates=cfg['memory_estimates'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['inspect','preflight'])
    args=p.parse_args()
    result=inspect_cache() if args.mode=='inspect' else cpu_preflight()
    print(json.dumps(result,indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
