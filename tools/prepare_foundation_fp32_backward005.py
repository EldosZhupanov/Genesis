"""CPU preparation only. Copy reviewed complete groups; never launch a kernel."""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from tools import foundation_fp32_backward005 as gate
from tools import audit_foundation_fp32_jit004 as audit


def seed():
    verified = audit.audit()
    old = audit.read(audit.OLD / 'POST_CACHE_INVENTORY.json')
    source = Path(old['cache'])
    dest = gate.PRIVATE_CACHE
    dest.mkdir(exist_ok=False)
    members = set(old['autotune'])
    for g in old['complete_groups']:
        directory = source / g['directory']
        group_name = '__grp__'+g['name']+'.json'
        children = audit.read(directory / group_name)['child_paths']
        audit.child_refs(directory, children)
        members.add(g['directory']+'/'+group_name)
        members.update(g['directory']+'/'+name for name in children)
    audit.require(len(members) == 545 and not members.intersection(old['excluded_files']), 'Unexpected cache seed scope')
    rewritten = []
    for rel in sorted(members):
        src, dst = source / rel, dest / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.name.startswith('__grp__'):
            data = audit.read(src)
            data['child_paths'] = {name: str(dst.parent / name) for name in data['child_paths']}
            dst.write_text(json.dumps(data, sort_keys=True, indent=2)+'\n')
            rewritten.append(rel)
        else:
            shutil.copyfile(src, dst)
            audit.require(audit.sha(dst) == old['sha256'][rel], 'Copy byte mismatch')
    audit.verify(old['sha256'], source)
    result = dict(source_cache=str(source), private_cache=str(dest), groups=old['complete_groups'],
        autotune=old['autotune'], sha256={rel: audit.sha(dest / rel) for rel in sorted(members)},
        source_file_sha256={rel: old['sha256'][rel] for rel in sorted(members)},
        rewritten_group_indices=rewritten, excluded_files=old['excluded_files'],
        source_unchanged=True, source_audit='FOUNDATION-FP32-JIT-CACHE-AUDIT-004/run002',
        complete_groups=67, autotune_records=9, absolute_child_refs=469,
        caveat='Cache compatibility/structural provenance only; not backward correctness or guaranteed hit')
    gate.legacy.snapshot(gate.DESIGN / 'CACHE_SEED.json', result)
    return result


def preflight():
    # Only this explicit CPU mode imports Torch. CUDA_VISIBLE_DEVICES must be empty.
    import os
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU-only preflight requires CUDA_VISIBLE_DEVICES empty')
    gate.settings()
    gate.verify_seed()
    gate.bind()
    result, oracles = gate.base.cpu_preflight()
    import torch
    original = torch.load(gate.DESIGN / 'CPU_ORACLES.pt', map_location='cpu', weights_only=True)
    for case, tensors in oracles.items():
        for name, tensor in tensors.items():
            values = tensor if isinstance(tensor, list) else [tensor]
            expected = original[case][name] if isinstance(tensor, list) else [original[case][name]]
            if not all(torch.equal(a, b) for a, b in zip(values, expected)):
                raise ValueError('Recomputed CPU oracle differs from frozen reference')
    result.update(experiment=gate.EXPERIMENT, execution_scope='CPU_ONLY_NO_GPU',
                  original_oracles_sha256=gate.base.sha(gate.DESIGN / 'CPU_ORACLES.pt'),
                  cache_verified_files=545, cuda_initialized=torch.cuda.is_initialized(),
                  execution_authorized=False)
    if result['cuda_initialized']:
        raise RuntimeError('Unexpected CUDA initialization')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['seed', 'preflight'])
    args = parser.parse_args()
    print(json.dumps(seed() if args.mode == 'seed' else preflight(), indent=2))
