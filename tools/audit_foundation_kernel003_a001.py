"""Read-only, standard-library audit of A001 run001's pre-worker PARTIAL stop.

No Torch/FLA/Triton/native/GPU queries. Not a numeric/kernel audit: no kernels ran.
"""
from pathlib import Path
import csv
import hashlib
import io
import json
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def audit(directory=None):
    run=directory or ROOT/'results/foundation_kernel_003/A001/run001'
    amendment=ROOT/'experiments/FOUNDATION-KERNEL-003/amendments/A001'
    meta=json.loads((run/'metadata.json').read_text())
    summary=json.loads((run/'SUMMARY.json').read_text())
    watch=json.loads((run/'WATCHDOG.json').read_text())
    events=[json.loads(line) for line in (run/'parent.jsonl').read_text().splitlines()]
    hashes=0
    for p,h in meta['source_sha256'].items():
        assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
        frozen=subprocess.check_output(['git','show',meta['git_commit']+':'+p],cwd=ROOT)
        assert hashlib.sha256(frozen).hexdigest()==h,p
        hashes+=1
    protected=json.loads((amendment/'PRESERVED_FILES.json').read_text())['sha256']
    for p,h in protected.items():
        assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
    cfg=json.loads((amendment/'CONFIG.json').read_text())
    assert cfg['max_additional_allocated_bytes']==512*2**20
    assert cfg['min_cuda_free_bytes']==1024*2**20 and cfg['budget_s']==300
    assert meta['git_dirty'] is False
    assert summary['OVERALL_KERNEL_GATE']=='PARTIAL'
    assert all(summary[k]=='NOT_TESTED' for k in ('CUDA_EXECUTION','FLA_IMPORT','RECURRENT_KERNEL','CHUNK_KERNEL','GRADIENTS','BF16','MEMORY_BUDGET'))
    assert not watch['SIGTERM'] and not watch['SIGKILL'] and watch['elapsed_s']<300
    assert 'exit_code' not in watch # worker never spawned
    assert not (run/'events.jsonl').exists() and not (run/'WORKER_SUMMARY.json').exists()
    assert not (run/'witnesses').exists() and not (run/'stdout.log').exists()
    for p,h in json.loads((run/'RAW_SHA256.json').read_text()).items():
        assert hashlib.sha256((run/p).read_bytes()).hexdigest()==h,p
    assert [e['monotonic_ns'] for e in events]==sorted(e['monotonic_ns'] for e in events)
    external=[e for e in events if e['stage']=='external']
    assert len(external)==3
    first=external[0]
    assert first['at']=='before_worker/device' and first['returncode'] is None
    assert 'TimeoutExpired' in first['error'] and ', 1)' in first['error']
    assert first['stdout'] is None and first['stderr'] is None
    assert first['call_end']>first['call_start']
    assert any(e['stage']=='parent_error' and 'subprocess.TimeoutExpired' in e['traceback'] for e in events)
    device,thermal=external[1:]
    assert device['at']=='after_worker/device' and device['returncode']==0
    assert thermal['at']=='after_worker/thermal' and thermal['returncode']==0
    fields=device['fields'].split(',')
    row=next(csv.reader(io.StringIO(device['stdout'])))
    observed=dict(zip(fields,[x.strip() for x in row],strict=True))
    temp,sm,mem,power=map(float,thermal['stdout'].strip().split(','))
    assert external[-1]['call_end']-first['call_start']<=watch['elapsed_s']
    return dict(audit='PASS',scope='Retention/chronology/protection only; no GPU numerical witnesses',
        frozen_git_commit=meta['git_commit'],source_hashes=hashes,protected_hashes=len(protected),
        overall='PARTIAL',gpu_workers_spawned=0,gpu_operator_cases=0,
        parent_elapsed_s=watch['elapsed_s'],first_smi_observed_wall_s=first['call_end']-first['call_start'],
        first_smi_timeout_s=1,external_gpu=observed,temperature_C=temp,clock_sm_MHz=sm,clock_mem_MHz=mem,
        instantaneous_power_W=power,CUDA_free_bytes=None,allocator_peak_bytes=None,
        kernel_latency=None,compilation_time=None)


if __name__=='__main__':print(json.dumps(audit(),indent=2))
