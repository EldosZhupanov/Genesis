"""Read-only CPU recomputation of003 raw GPU data, never a campaign replay."""
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
os.environ['CUDA_VISIBLE_DEVICES']=''
from tools import foundation_fp32_backward003 as gate
from tools import audit_foundation_fp32_backward001 as inherited


def audit():
    gate.bind();result=inherited.audit();run=gate.RESULT/'run001';cfg=gate.settings()
    events=gate.events_at(run);summary=gate.base.read(run/'SUMMARY.json')
    parent=[json.loads(s) for s in (run/'parent.jsonl').read_text().splitlines()]
    spawned=[x for x in parent if x['event']=='spawn']
    assert not spawned or spawned[0]['name']=='worker'
    exited=next((x for x in parent if x['event']=='exit' and x['name']=='worker'),None)
    if exited:assert all(x['monotonic']>exited['monotonic'] for x in spawned if x['name'].startswith('telemetry_'))
    verified=[x for x in events if x['stage']=='cuda_intake_verified']
    for x in verified:gate.prior.validate_intake(x,cfg)
    fla=next((x for x in events if x['stage']=='FLA_import'),None)
    if fla:assert verified and verified[0]['monotonic_ns']<fla['monotonic_ns']
    seed=gate.base.read(gate.DESIGN/'CACHE_SEED.json');eligible={x['hash']:x for x in seed['groups']}
    comp=[x for x in events if x['stage']=='compiler_return']
    for x in comp:
        if x['cache_status']=='INHERITED_DISK_HIT':
            g=eligible[x['hash']];assert x['cubin_sha256']==seed['sha256'][g['directory']+'/'+g['name']+'.cubin']
    witnessed={x['path'] for x in events if x['stage']=='witness'}
    files={str(p.relative_to(run)) for p in (run/'witnesses').rglob('*') if p.is_file()} if (run/'witnesses').exists() else set()
    if summary['LOGGER_INTEGRATION']=='PASS':assert witnessed==files and witnessed
    if summary['FP32_GATE']=='GO':
        assert summary['LOGGER_INTEGRATION']=='PASS' and summary['SUPERVISOR']=='PASS'
        assert verified and summary['CUDA_INTAKE']=='PASS' and len(witnessed)==9
        assert len([x for x in events if x['stage']=='gradient_pass'])==4
        for case in cfg['cases']:
            for repeat in (0,1):
                norms=[x for x in events if x['stage']=='gradient_norm' and x['tag']==case+'/repeat'+str(repeat)]
                assert len(norms)==12 and {x['name'] for x in norms}==set(gate.base.NAMES)
                assert all(x['norm']>0 for x in norms)
    assert not any(x.get('execution_scope')=='CPU_MOCK_NOT_GPU' for x in events)
    assert not (run/'CPU_MOCK_ONLY.txt').exists()
    result.update(cuda_intake=summary['CUDA_INTAKE'],logger_integration=summary['LOGGER_INTEGRATION'],supervisor=summary['SUPERVISOR'],
        telemetry_completeness=summary['TELEMETRY_COMPLETENESS'],telemetry=summary['telemetry_results'],native_intake=verified,
        compiler_calls=len(comp),cache_load_compile_wall_s=sum(x['seconds'] for x in comp),
        inherited_hits=sum(x['cache_status']=='INHERITED_DISK_HIT' for x in comp),cold_misses=sum(x['cache_status']=='COLD_MISS' for x in comp),
        cache_return_events=comp,unjournaled_files=sorted(files-witnessed),first_error=summary.get('first_error') or summary.get('parent_first_error'))
    return result

if __name__=='__main__':print(json.dumps(audit(),indent=2))
