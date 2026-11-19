"""CPU-only independent recomputation of the kernel003 *blocked design* record.

Never imports FLA/Triton or calls CUDA. Does not certify unexecuted GPU kernels.
"""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]


def audit():
    import torch
    from genesis.foundation_gdn import scan,triangular_chunk
    torch.set_num_threads(2)
    exp=ROOT/'experiments/FOUNDATION-KERNEL-003'
    cfg=json.loads((exp/'CONFIG.json').read_text())
    protected=json.loads((exp/'PRESERVED_FILES.json').read_text())['sha256']
    for p,h in protected.items():
        assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
    index=json.loads((exp/'preflight/INDEX.json').read_text())
    forward=gradient=0
    for case in index['cases']:
        path=exp/'preflight'/(case['id']+'.pt')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==case['sha256']
        data=torch.load(path,weights_only=True)
        xs=[x.double().requires_grad_(case['gradient']) for x in data['inputs']]
        o,s=scan(*xs);a,h=triangular_chunk(*xs,chunk_size=16)
        for got,expected in ((o,data['output']),(s,data['state']),(a,data['output']),(h,data['state'])):
            assert torch.allclose(got,expected,atol=1e-10,rtol=1e-9)
        forward+=1
        if case['gradient']:
            # Deliberately restate the objective instead of importing runner objective.
            loss=o.square().sum()/o.numel()+s.square().sum()/s.numel()
            other=a.square().sum()/a.numel()+h.square().sum()/h.numel()
            grads=torch.autograd.grad(loss,xs)
            alt=torch.autograd.grad(other,xs)
            for got,independent,expected in zip(grads,alt,data['gradients']):
                assert torch.allclose(got,expected,atol=1e-10,rtol=1e-8)
                assert torch.allclose(independent,expected,atol=1e-10,rtol=1e-8)
                assert not torch.allclose(torch.zeros_like(expected),expected,atol=1e-10,rtol=1e-8)
                gradient+=1
    # Source-derived mandatory workspace is already the entire candidate cap.
    for row in cfg['memory_estimates']:
        assert row['triton_autotune_l2_flush_bytes']==256*2**20
        assert row['payload_bytes']>0
        assert row['triton_autotune_l2_flush_bytes']+row['payload_bytes']>cfg['max_additional_allocated_bytes']
    assert cfg['execution_authorized'] is False
    evidence=json.loads((ROOT/'results/foundation_kernel_003/design001/static_memory_evidence.json').read_text())
    for p,record in evidence.items():
        local=ROOT/'.venv/lib/python3.12/site-packages/triton'/p
        assert hashlib.sha256(local.read_bytes()).hexdigest()==record['sha256']
    assert not any((ROOT/'results/foundation_kernel_003').glob('run*'))
    return dict(audit='PASS',research_status='BLOCKED_STATIC_MEMORY',protected_files=len(protected),
                cpu_cases=forward,gradient_tensors=gradient,gpu_cases=0,
                scope='CPU/source recomputation only; no optimized GPU qualification',
                fla_imported='fla' in sys.modules,triton_imported='triton' in sys.modules,
                cuda_initialized=torch.cuda.is_initialized())


if __name__=='__main__':
    print(json.dumps(audit(),indent=2))
