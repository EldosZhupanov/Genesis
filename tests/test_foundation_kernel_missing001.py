"""Explicit CPU-only design/cache audit tests. No GPU queries or kernels."""
import json
from pathlib import Path
import subprocess
import sys

import pytest
from tools import foundation_kernel_missing001 as audit


def fixture_cache(tmp_path):
    base=tmp_path/'cache';group=base/'HASH';group.mkdir(parents=True)
    name='kernel'
    for suffix in ('.source','.ttir','.ttgir','.llir'):(group/(name+suffix)).write_text('source')
    (group/(name+'.ptx')).write_text('.target sm_89')
    (group/(name+'.cubin')).write_bytes(b'\x7fELFbinary')
    (group/(name+'.json')).write_text(json.dumps(dict(target=dict(backend='cuda',arch=89,warp_size=32),triton_version='3.7.1',hash='hex')))
    (group/('__grp__'+name+'.json')).write_text(json.dumps(dict(child_paths={p.name:str(p) for p in group.iterdir()})))
    partial=base/'PARTIAL';partial.mkdir();(partial/'kernel.ptx').write_text('unfinished')
    return base,group


def test_cache_read_only_complete_and_partial(tmp_path):
    base,group=fixture_cache(tmp_path)
    before={str(p):p.read_bytes() for p in base.rglob('*') if p.is_file()}
    result=audit.inspect_cache(base)
    assert len(result['complete_groups'])==1
    assert len(result['reusable_files'])==8
    assert result['excluded_files']==['PARTIAL/kernel.ptx']
    assert before=={str(p):p.read_bytes() for p in base.rglob('*') if p.is_file()}


@pytest.mark.parametrize('field',['arch','version','child','binary','ptx'])
def test_cache_rejects_mismatched_or_incomplete_artifacts(tmp_path,field):
    base,group=fixture_cache(tmp_path)
    meta=group/'kernel.json'
    if field in ('arch','version'):
        data=json.loads(meta.read_text())
        if field=='arch':data['target']['arch']=90
        else:data['triton_version']='different'
        meta.write_text(json.dumps(data))
    elif field=='child':
        p=group/'__grp__kernel.json';d=json.loads(p.read_text());d['child_paths']['kernel.cubin']='/tmp/elsewhere';p.write_text(json.dumps(d))
    elif field=='binary':(group/'kernel.cubin').write_bytes(b'incomplete')
    else:(group/'kernel.ptx').write_text('.target sm_90')
    with pytest.raises(ValueError):audit.inspect_cache(base)


def test_hash_mismatch_is_blocking(tmp_path):
    p=tmp_path/'x';p.write_bytes(b'old');manifest={'x':audit.sha(p)}
    audit.verify_manifest(manifest,tmp_path)
    p.write_bytes(b'new')
    with pytest.raises(ValueError):audit.verify_manifest(manifest,tmp_path)


def test_design_cannot_authorize_campaign():
    cfg=audit.settings()
    assert cfg['design_status']=='GO_DESIGN_ONLY' and cfg['execution_authorized'] is False
    assert not hasattr(audit,'run') and not hasattr(audit,'worker')
    result=subprocess.run([sys.executable,'-B',str(Path(audit.__file__)),'run'],capture_output=True,text=True)
    assert result.returncode==2 and 'invalid choice' in result.stderr


def test_import_has_no_torch_fla_triton():
    result=subprocess.run([sys.executable,'-B','-c',
        'import sys;from tools import foundation_kernel_missing001;assert not any(x in sys.modules for x in ("torch","fla","triton"))'],capture_output=True,text=True,cwd=audit.ROOT)
    assert result.returncode==0,result.stderr


def test_owned_descendant_termination_with_bounded_observation(tmp_path):
    # kill(2) delivery and the observer's next /proc read need not be simultaneous.
    # Retain the old immediate-state assertion failure; check bounded settlement.
    import os
    import signal
    import time
    supervisor=audit.parent.Supervisor(tmp_path/'run',budget=2,work=1,cleanup=1.6)
    marker=tmp_path/'descendant'
    unrelated=subprocess.Popen([sys.executable,'-c','import time;time.sleep(5)'],start_new_session=True)
    try:
        code='import subprocess,sys,time;p=subprocess.Popen([sys.executable,"-c","import time;time.sleep(5)"]);'+f'open({str(marker)!r},"w").write(str(p.pid));time.sleep(5)'
        with pytest.raises(TimeoutError):supervisor.execute([sys.executable,'-c',code],'child',timeout=.3)
        assert unrelated.poll() is None
        stat=Path('/proc')/marker.read_text()/'stat';end=time.monotonic()+.25
        while stat.exists() and stat.read_text().split()[2]!='Z' and time.monotonic()<end:time.sleep(.001)
        assert not stat.exists() or stat.read_text().split()[2]=='Z'
        assert not supervisor.owned
    finally:
        supervisor.finish();os.killpg(unrelated.pid,signal.SIGKILL);unrelated.wait()
