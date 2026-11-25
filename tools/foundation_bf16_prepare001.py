"""CPU-only artifacts and read-only dependency/cache inspection for BF16001."""
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
DESIGN=ROOT/'experiments/FOUNDATION-BF16-001'
OUT=ROOT/'results/foundation_bf16_001/preparation'
DEPS=Path('/home/eldos/.cache/genesis/foundation_kernel_003_deps')
PRIVATE=DEPS/'triton_bf16_001_run001'
NAMES=('q','k','v','log_alpha','beta','initial_state')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,d):
    with Path(p).open('x') as f:json.dump(d,f,indent=2,sort_keys=True);f.write('\n')
def verify(mapping,root=ROOT):
    for p,h in mapping.items():
        if sha(root/p)!=h:raise ValueError('Hash changed: '+p)
    return len(mapping)
def cache_review(copy=False):
    inventory=read(ROOT/'results/foundation_fp32_backward_005/post_run_audit/POST_CACHE_SHA256.json')
    cache=Path(inventory['cache']);verify(inventory['sha256'],cache)
    assert {str(p.relative_to(cache)) for p in cache.rglob('*') if p.is_file()}==set(inventory['sha256'])
    groups=[];children_set=set()
    for index in sorted(cache.glob('*/__grp__*.json')):
        children=read(index)['child_paths'];gd=index.parent;name=index.name[len('__grp__'):-5]
        assert all(Path(p).resolve()==(gd/n).resolve() and Path(p).is_file() for n,p in children.items())
        meta=read(gd/(name+'.json'));h=meta['hash']
        assert base64.b32encode(bytes.fromhex(h)).decode().rstrip('=')==gd.name
        assert meta['target']['arch']==89 and meta['triton_version']=='3.7.1'
        assert meta['TRITON_F32_DEFAULT']=='ieee' and (gd/(name+'.cubin')).is_file()
        source=(gd/(name+'.source')).read_text();types=sorted(set(re.findall(r'!tt.ptr<([^>,]+)',source)))
        g=dict(directory=gd.name,name=name,hash=h,cubin_sha256=sha(gd/(name+'.cubin')),
            pointer_types=types,num_warps=meta['num_warps'],num_stages=meta['num_stages'],
            dtype_reuse='POTENTIALLY_SHARED_FP32_GATES_ONLY' if name=='chunk_local_cumsum_scalar_kernel' else 'BF16_NEW_OR_UNKNOWN_EXACT_SPECIALIZATION',
            source_sha256=sha(gd/(name+'.source')),files={n:sha(gd/n) for n in children})
        groups.append(g);children_set|={str((gd/n).relative_to(cache)) for n in children};children_set.add(str(index.relative_to(cache)))
    autotunes=sorted(str(p.relative_to(cache)) for p in cache.glob('*/*.autotune.json'))
    assert len(groups)==73 and len(autotunes)==11 and len(inventory['sha256'])==596
    reusable=children_set|set(autotunes);excluded=sorted(set(inventory['sha256'])-reusable)
    if copy:
        PRIVATE.mkdir(exist_ok=False)
        for rel in sorted(reusable):
            src=cache/rel;dst=PRIVATE/rel;dst.parent.mkdir(exist_ok=True,parents=True)
            if src.name.startswith('__grp__'):
                d=read(src);d['child_paths']={n:str(dst.parent/n) for n in d['child_paths']};dst.write_text(json.dumps(d))
            else:shutil.copyfile(src,dst)
    verify(inventory['sha256'],cache)
    seed=dict(source_cache=str(cache),private_cache=str(PRIVATE),groups=groups,autotunes=autotunes,
        excluded_files=excluded,source_sha256=inventory['sha256'],
        sha256={str(p.relative_to(PRIVATE)):sha(p) for p in sorted(PRIVATE.rglob('*')) if p.is_file()} if copy else {},
        source_unchanged=True,caveat='FP32 binary never substituted for a BF16 specialization; exact compiler hash and CUBIN must match.')
    return seed

def references():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    from genesis.foundation_gdn import scan,triangular_chunk
    torch.set_num_threads(2);records={};metrics=[]
    def objective(o,s):return o.square().mean()+s.square().mean()
    def metric(a,b):
        a,b=a.double(),b.double();return dict(max_abs=float((a-b).abs().max()),relative_l2=float((a-b).norm()/b.norm().clamp_min(1e-30)))
    for regime in ('unit','negative'):
        old=ROOT/f'experiments/FOUNDATION-KERNEL-003/preflight/fp32_T64_{regime}_nonzero.pt'
        original=torch.load(old,map_location='cpu',weights_only=True)['inputs']
        inputs=[x.to(torch.bfloat16 if i<3 else torch.float32) for i,x in enumerate(original)]
        record=dict(inputs=inputs,original_inputs=original,source_fixture=str(old.relative_to(ROOT)),source_sha256=sha(old))
        for prefix,values in [('original',original),('quantized',inputs)]:
            xs=[x.double().requires_grad_(True) for x in values]
            allrefs={}
            for label,fn in [('scan',scan),('triangular',triangular_chunk)]:
                o,s=fn(*xs);grad=torch.autograd.grad(objective(o,s),xs)
                allrefs[label]=dict(output=o.detach(),state=s.detach(),gradients=[g.detach() for g in grad])
            for label in ('output','state'):
                assert torch.allclose(allrefs['scan'][label],allrefs['triangular'][label],atol=1e-10,rtol=1e-9)
            for a,b in zip(allrefs['scan']['gradients'],allrefs['triangular']['gradients']):assert torch.allclose(a,b,atol=1e-10,rtol=1e-8)
            record[prefix]=allrefs
        a,b=record['original']['scan'],record['quantized']['scan']
        for label in ('output','state'):
            dtype=torch.bfloat16 if label=='output' else torch.float32
            metrics.append(dict(regime=regime,tensor=label,input_quantization=metric(b[label],a[label]),interface_rounding=metric(b[label].to(dtype),b[label])))
        for i,name in enumerate(NAMES):
            g=b['gradients'][i];metrics.append(dict(regime=regime,tensor=name,
                input_quantization=metric(g,a['gradients'][i]),interface_rounding=metric(g.to(inputs[i].dtype),g)))
        path=DESIGN/f'fixture_{regime}.pt';assert not path.exists();torch.save(record,path);records[regime]=sha(path)
    assert not torch.cuda.is_initialized() and 'fla' not in sys.modules and 'triton' not in sys.modules
    return dict(status='CPU_REFERENCE_PASS',fixture_sha256=records,error_decomposition=metrics,cuda_initialized=False)
if __name__=='__main__':
    if sys.argv[1]=='cache':write(DESIGN/'CACHE_SEED.json',cache_review(copy=True))
    elif sys.argv[1]=='references':write(OUT/'CPU_REFERENCES.json',references())
    else:raise SystemExit('cache|references (CPU only)')
