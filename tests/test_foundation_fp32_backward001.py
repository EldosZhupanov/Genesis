"""CPU-only new supervisor/cache-contract tests; old frozen tests untouched."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest
from tools import foundation_fp32_backward001 as g


def sup(tmp_path,**kw):return g.Supervisor(tmp_path/'run',**dict(budget=2,work=1,cleanup=1.6,**kw))
def py(code):return [sys.executable,'-c',code]


def test_config_matches_approved_contract_and_matrix():
    cfg=g.settings();assert cfg['cases']==['fp32_T64_unit_nonzero','fp32_T64_negative_nonzero']
    assert cfg['max_additional_allocated_bytes']==512*2**20
    assert cfg['memory_estimates'][0]['estimated_allocated_bound_bytes']<cfg['max_additional_allocated_bytes']


def test_import_does_not_load_torch_fla_triton():
    p=subprocess.run(py('import sys;from tools import foundation_fp32_backward001;assert not any(x in sys.modules for x in ("torch","fla","triton"))'),capture_output=True,text=True,cwd=g.ROOT)
    assert p.returncode==0,p.stderr


def test_timeout_before_worker_no_retry_and_streams(tmp_path):
    s=sup(tmp_path)
    try:
        with pytest.raises(TimeoutError):s.execute(py('import os,time;os.write(1,b"OUT");os.write(2,b"ERR");time.sleep(4)'),'query',timeout=.2)
        assert s.first_error['type']=='TimeoutError' and 'Traceback' in s.first_error['traceback']
        assert (s.output/'001_query.stdout').read_text()=='OUT'
        assert (s.output/'001_query.stderr').read_text()=='ERR'
        with pytest.raises(RuntimeError):s.execute(py('pass'),'worker',worker=True)
        assert not s.worker_started and not s.owned
    finally:assert s.finish()<2


def test_success_then_exactly_one_worker(tmp_path):
    s=sup(tmp_path)
    try:
        s.execute(py('print("SMI")'),'query',timeout=.5)
        s.execute(py('print("GPUstub")'),'worker',worker=True)
        with pytest.raises(RuntimeError):s.execute(py('pass'),'second',worker=True)
        assert not s.owned
    finally:s.finish()


@pytest.mark.parametrize('exit_leader',[False,True])
def test_leader_and_descendant_settle_unrelated_stays_alive(tmp_path,exit_leader):
    s=sup(tmp_path);marker=tmp_path/'child'
    unrelated=subprocess.Popen(py('import time;time.sleep(4)'),start_new_session=True)
    try:
        code='import subprocess,sys,time;p=subprocess.Popen([sys.executable,"-c","import time;time.sleep(4)"]);'+f'open({str(marker)!r},"w").write(str(p.pid));'+('' if exit_leader else 'time.sleep(4)')
        if exit_leader:s.execute(py(code),'query',timeout=.5)
        else:
            with pytest.raises(TimeoutError):s.execute(py(code),'query',timeout=.3)
        assert unrelated.poll() is None and not s.owned
        p=Path('/proc')/marker.read_text()/'stat'
        assert not p.exists() or p.read_text().rsplit(')',1)[1].split()[0] in ('Z','X')
        events=[json.loads(x) for x in (s.output/'parent.jsonl').read_text().splitlines()]
        assert any(x['event']=='cleanup_settled' for x in events)
    finally:s.finish();os.killpg(unrelated.pid,signal.SIGKILL);unrelated.wait()


def test_async_observation_keeps_leader_pinned_until_settlement(tmp_path,monkeypatch):
    s=sup(tmp_path);real=g.group_members;seen=[]
    def delayed(pid):
        observed=os.waitid(os.P_PID,pid,os.WEXITED|os.WNOHANG|os.WNOWAIT)
        seen.append(observed is not None)
        if len(seen)<6:return [dict(pid=pid,state='R',starttime='0')]
        return real(pid)
    monkeypatch.setattr(g,'group_members',delayed)
    try:
        s.execute(py('pass'),'query',timeout=.5)
        assert len(seen)>=6 and all(seen) and not s.owned
    finally:s.finish()


def test_unsettled_group_bounded_and_first_error_preserved(tmp_path,monkeypatch):
    s=sup(tmp_path);real=g.group_members
    monkeypatch.setattr(g,'group_members',lambda pid:[dict(pid=pid,state='R',starttime='0')])
    t=time.monotonic()
    try:
        with pytest.raises(TimeoutError):s.execute(py('import time;time.sleep(3)'),'query',timeout=.2)
        assert time.monotonic()-t<.5 and s.first_error['type']=='TimeoutError'
        first=s.first_error.copy();s.fail(RuntimeError('secondary'));assert s.first_error==first
    finally:monkeypatch.setattr(g,'group_members',real);s.finish()


@pytest.mark.parametrize('where',['parent','child'])
def test_creation_inside_absolute_deadline(tmp_path,where):
    s=g.Supervisor(tmp_path/'run',budget=.8,work=.15,cleanup=.6);t=time.monotonic()
    try:
        with pytest.raises(TimeoutError):s.execute(py('import time;time.sleep(4)'),'creation',parent_delay=1 if where=='parent' else 0,child_delay=1 if where=='child' else 0)
        assert not s.owned
    finally:s.finish()
    assert time.monotonic()-t<.8


def test_partial_status_and_scientific_failure_priority():
    r=g.reconcile(None,dict(type='TimeoutError'),20)
    assert r['FP32_BACKWARD']=='NOT_TESTED' and r['MEMORY']=='PARTIAL' and r['FP32_GATE']=='PARTIAL'
    scientific=g.initial_status();scientific.update(GRADIENTS='FAIL',FP32_GATE='NO-GO')
    r=g.reconcile(scientific,dict(type='TimeoutError'),20)
    assert r['FP32_GATE']=='NO-GO' and r['OVERALL_PRIMITIVE_GATE']=='PARTIAL' and r['BF16']=='NOT_TESTED'


def test_no_gpu_worker_without_supervisor(tmp_path):
    p=subprocess.run([sys.executable,'-B',g.__file__,'worker','--output',str(tmp_path),'--started','0'],capture_output=True,text=True)
    assert p.returncode!=0 and 'Owned supervisor required' in p.stderr
    assert not (tmp_path/'events.jsonl').exists()


def test_private_cache_paths_and_old_bytes_unchanged(tmp_path,monkeypatch):
    root=tmp_path/'root';source=tmp_path/'old';dest=tmp_path/'new';folder=source/'GROUP';folder.mkdir(parents=True)
    binary=folder/'kernel.cubin';binary.write_bytes(b'\x7fELFtest')
    group=folder/'__grp__kernel.json';group.write_text(json.dumps(dict(child_paths={binary.name:str(binary)})))
    files={str(p.relative_to(source)):g.sha(p) for p in folder.iterdir()}
    manifest=dict(sha256=files,reusable_files=list(files),complete_groups=[])
    path=root/'experiments/FOUNDATION-KERNEL-MISSING-001/CACHE_REVIEW.json';path.parent.mkdir(parents=True);path.write_text(json.dumps(manifest))
    monkeypatch.setattr(g,'ROOT',root);monkeypatch.setattr(g,'PRIVATE_CACHE',dest)
    monkeypatch.setattr(g.cache_audit,'OLD_CACHE',source);monkeypatch.setattr(g.cache_audit,'inspect_cache',lambda:manifest)
    result=g.seed_cache()
    assert g.sha(binary)==files['GROUP/kernel.cubin']
    assert g.sha(group)==files['GROUP/__grp__kernel.json']
    child=g.read(dest/'GROUP/__grp__kernel.json')['child_paths']['kernel.cubin']
    assert Path(child)==dest/'GROUP/kernel.cubin' and Path(child).exists()
    assert len(result['sha256'])==2
    with pytest.raises(FileExistsError):g.seed_cache()
