"""Pure CPU observability tests; no real torch import or CUDA use by this tool."""
import ast
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace as NS

import pytest

from tools.foundation_cuda_diagnostic import (
    THRESHOLD, analyze, append, external, kill_owned_group, parse_smi, stages,
)


def fake_torch(free=THRESHOLD-1):
    cuda = NS(is_initialized=lambda: False, is_available=lambda: True,
              init=lambda: None, mem_get_info=lambda device: (free, 6*2**30),
              memory_allocated=lambda device: 0, memory_reserved=lambda device: 0,
              get_device_properties=lambda device: NS(name='fake', major=8, minor=9,
                                                      total_memory=6*2**30))
    return NS(__version__='fake', version=NS(cuda='fake'), cuda=cuda,
              set_num_threads=lambda n: None,
              backends=NS(cuda=NS(matmul=NS(allow_tf32=True)), cudnn=NS(allow_tf32=True)))


@pytest.mark.parametrize('free',[THRESHOLD-1,THRESHOLD,THRESHOLD+1])
def test_exact_memory_written_before_threshold_decision(tmp_path,free):
    path=tmp_path/'worker.jsonl'
    stages(lambda: fake_torch(free),lambda stage,**v:append(path,'fake',stage,**v),lambda:{})
    events=[json.loads(x) for x in path.read_text().splitlines()]
    names=[x['stage'] for x in events]
    assert names.index('cuda_memory')<names.index('allocator_allocated')<names.index('intake_observation')
    observed=next(x for x in events if x['stage']=='cuda_memory')
    assert observed['free_bytes']==free and observed['exact_bytes']
    decision=next(x for x in events if x['stage']=='intake_observation')
    assert (decision['status']=='READY')==(free>=THRESHOLD)
    assert names[-1]=='worker_complete'  # low free memory remains an observation
    assert all(a['monotonic_ns']<=b['monotonic_ns'] for a,b in zip(events,events[1:]))


def test_exact_memory_survives_later_allocator_error(tmp_path):
    path=tmp_path/'worker.jsonl';torch=fake_torch()
    def fail(_):raise RuntimeError('injected allocator read error')
    torch.cuda.memory_allocated=fail
    with pytest.raises(RuntimeError,match='injected'):
        stages(lambda:torch,lambda stage,**v:append(path,'fake',stage,**v),lambda:{})
    assert json.loads(path.read_text().splitlines()[-1])['stage']=='cuda_memory'


def test_smi_precision_unknowns_and_shape():
    value=parse_smi('0, GPU-xyz, Example, 591.62, 6141, 0, 5920\n')[0]
    assert value['free_bytes_from_MiB']==5920*2**20
    assert value['resolution_bytes']==2**20 and not value['exact_bytes']
    assert parse_smi('0, GPU-xyz, Example, 591.62, N/A, N/A, N/A')[0]['free_bytes_from_MiB'] is None
    with pytest.raises(ValueError):parse_smi('not,a,complete,row')


def test_cli_parses_help_without_importing_torch():
    path=Path(__file__).resolve().parents[1]/'tools/foundation_cuda_diagnostic.py'
    ast.parse(path.read_text())
    p=subprocess.run([sys.executable,str(path),'--help'],capture_output=True,text=True,timeout=5)
    assert p.returncode==0 and 'usage:' in p.stdout and not p.stderr


def test_external_parse_and_timeout_keep_raw_output(tmp_path,monkeypatch):
    monkeypatch.setattr(subprocess,'run',lambda *a,**k:NS(returncode=0,stdout='malformed',stderr='warning'))
    with pytest.raises(ValueError):external(tmp_path,'parse_error',lambda:3)
    event=json.loads((tmp_path/'external.jsonl').read_text().splitlines()[0])
    assert event['stdout']=='malformed' and event['stderr']=='warning'
    assert event['returncode']==0 and event['parse_error']
    def timeout(*args,**kwargs):
        raise subprocess.TimeoutExpired('fake',.1,output=b'partial',stderr=b'partialerror')
    monkeypatch.setattr(subprocess,'run',timeout)
    with pytest.raises(subprocess.TimeoutExpired):external(tmp_path,'timeout',lambda:3)
    event=json.loads((tmp_path/'external.jsonl').read_text().splitlines()[-1])
    assert event['stdout']=='partial' and event['stderr']=='partialerror' and event['returncode'] is None


def test_external_deadline_prevents_new_subprocess(tmp_path,monkeypatch):
    def forbidden(*a,**k):raise AssertionError('Must not launch after deadline')
    def expired():raise TimeoutError('worker budget')
    monkeypatch.setattr(subprocess,'run',forbidden)
    with pytest.raises(TimeoutError,match='worker budget'):external(tmp_path,'expired',expired)


def test_analysis_uses_uuid_instead_of_index_zero(tmp_path):
    directory=tmp_path/'trial01';directory.mkdir()
    append(directory/'worker.jsonl','fake','cuda_memory',free_bytes=4,total_bytes=10)
    append(directory/'worker.jsonl','fake','device_identity',uuid='GPU-bbbb')
    append(directory/'external.jsonl','fake','cuda_memory/gpu',GPUs=[
        {'index':'0','uuid':'GPU-aaaa','free_bytes_from_MiB':99},
        {'index':'1','uuid':'GPU-bbbb','free_bytes_from_MiB':8}])
    row=analyze(tmp_path)[0]
    assert row['smi_free_bytes_from_MiB']==8 and row['smi_minus_cuda_free_bytes']==4
    assert row['identity_matched']


def test_group_cleanup_after_leader_exits():
    code='import subprocess,sys; child=subprocess.Popen([sys.executable,"-c","import time;time.sleep(30)"]);print(child.pid,flush=True)'
    leader=subprocess.Popen([sys.executable,'-c',code],stdout=subprocess.PIPE,
                            text=True,start_new_session=True)
    descendant=int(leader.stdout.readline());leader.wait(timeout=3)
    try:
        assert leader.poll()==0
        cleanup=kill_owned_group(leader)
        assert cleanup['signal']=='SIGKILL' and cleanup['outcome']=='SIGNAL_SENT'
        deadline=time.monotonic()+2
        while time.monotonic()<deadline:
            status=Path(f'/proc/{descendant}/status')
            if not status.exists() or '\nState:\tZ' in status.read_text():break
            time.sleep(.01)
        else:raise AssertionError('Owned descendant survived group cleanup')
    finally:
        kill_owned_group(leader)
        leader.stdout.close()
