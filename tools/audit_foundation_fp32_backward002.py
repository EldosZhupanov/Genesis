"""CPU-only independent witness recomputation and CUDA-first trace audit."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from tools import foundation_fp32_backward002 as new
from tools import audit_foundation_fp32_backward001 as inherited


def audit():
    new.bind()
    result=inherited.audit()
    run=new.RESULT/'run001';cfg=new.settings()
    events=[json.loads(x) for x in (run/'events.jsonl').read_text().splitlines()] if (run/'events.jsonl').exists() else []
    parent=[json.loads(x) for x in (run/'parent.jsonl').read_text().splitlines()]
    spawned=[x for x in parent if x['event']=='spawn']
    if spawned:assert spawned[0]['name']=='worker'
    worker_exit=next((x for x in parent if x['event']=='exit' and x.get('name')=='worker'),None)
    telemetry_spawns=[x for x in spawned if x['name'].startswith('telemetry_')]
    if telemetry_spawns and worker_exit:assert all(x['monotonic']>worker_exit['monotonic'] for x in telemetry_spawns)
    verified=[x for x in events if x['stage']=='cuda_intake_verified']
    if verified:
        for record in verified:new.validate_intake(record,cfg)
        fla=next((x for x in events if x['stage']=='FLA_import'),None)
        if fla:assert verified[0]['monotonic_ns']<fla['monotonic_ns']
    summary=new.base.read(run/'SUMMARY.json')
    compiled=[x for x in events if x['stage']=='compiler_return']
    seed=new.base.read(new.DESIGN/'CACHE_SEED.json');by_hash={x['hash']:x for x in seed['groups']}
    for x in compiled:
        if x['cache_status']=='INHERITED_DISK_HIT':
            old=by_hash[x['hash']];assert x['cubin_sha256']==seed['sha256'][old['directory']+'/'+old['name']+'.cubin']
    if summary['FP32_GATE']=='GO':assert verified and summary['CUDA_INTAKE']=='PASS'
    assert summary['BF16']=='NOT_TESTED' and summary['OVERALL_PRIMITIVE_GATE']=='PARTIAL'
    # Telemetry remains incomplete for contemporaneous performance conditions,
    # even when both post-worker observations succeed.
    assert summary['TELEMETRY_COMPLETENESS'] in ('PARTIAL','UNAVAILABLE')
    result.update(cuda_intake=summary['CUDA_INTAKE'],cache_reuse=summary['CACHE_REUSE'],
                  telemetry_completeness=summary['TELEMETRY_COMPLETENESS'],telemetry_results=summary['telemetry_results'],
                  compiler_invocations=len(compiled),compiler_seconds=sum(x['seconds'] for x in compiled),
                  inherited_disk_hits=sum(x['cache_status']=='INHERITED_DISK_HIT' for x in compiled),
                  cold_misses=sum(x['cache_status']=='COLD_MISS' for x in compiled),native_intake=verified,
                  first_stop=summary.get('first_error') or summary.get('parent_first_error'))
    return result

if __name__=='__main__':print(json.dumps(audit(),indent=2))
