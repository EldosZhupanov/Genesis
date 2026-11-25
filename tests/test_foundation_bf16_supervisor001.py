"""Fresh stdlib-only lifecycle tests; no Torch import/fork mixture."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import pytest
from tools import foundation_bf16_001 as g

def test_parent_import_is_stdlib_only():
    code='from tools import foundation_bf16_001; import sys; assert not any(x in sys.modules for x in ("torch","triton","fla"))'
    p=subprocess.run([sys.executable,'-B','-c',code],cwd=g.ROOT,capture_output=True,text=True,timeout=5)
    assert p.returncode==0,p.stderr

def test_refusal_is_hermetic_even_with_old_claims(tmp_path,monkeypatch):
    result=tmp_path/'synthetic_result';result.mkdir();claim=result/'CAMPAIGN_CLAIM.json';claim.write_text('existing synthetic claim')
    before=claim.read_bytes();monkeypatch.setattr(g,'RESULT',result)
    with pytest.raises(PermissionError):g.verify_approval(None)
    assert claim.read_bytes()==before

def test_approval_refuses_repository_record(tmp_path):
    with pytest.raises(PermissionError,match='external'):g.verify_approval(g.DESIGN/'NEVER_CREATE_OWNER_APPROVAL.json')

def test_absolute_deadlines_account_for_prefix(tmp_path):
    origin=time.monotonic()-.1;s=g.parent.Supervisor(tmp_path/'absolute',budget=2,work=1,cleanup=1.7,campaign_started=origin)
    try:
        assert abs(s.work_end-origin-1)<.02 and abs(s.cleanup_end-origin-1.7)<.02
        assert s.hard_end<origin+2
    finally:s.finish()

def test_owned_timeout_stops_once_and_keeps_stdout(tmp_path):
    s=g.parent.Supervisor(tmp_path/'timeout',budget=1.5,work=.35,cleanup=1.1)
    began=time.monotonic()
    try:
        with pytest.raises(TimeoutError):s.execute([sys.executable,'-u','-c','import time;print("before timeout",flush=True);time.sleep(5)'],'worker',worker=True)
        with pytest.raises(RuntimeError):s.execute([sys.executable,'-c','pass'],'no_retry',worker=True)
    finally:s.finish()
    assert not s.owned and time.monotonic()-began<1.5
    assert 'before timeout' in (tmp_path/'timeout/001_worker.stdout').read_text()

def test_owned_worker_and_unrelated_process(tmp_path):
    unrelated=subprocess.Popen([sys.executable,'-c','import time;time.sleep(10)'])
    s=g.parent.Supervisor(tmp_path/'owned',budget=2,work=1,cleanup=1.7)
    try:
        s.execute([sys.executable,'-c','print("owned")'],'worker',worker=True)
        assert unrelated.poll() is None
    finally:
        s.finish();unrelated.terminate();unrelated.wait(timeout=2)
    assert not s.owned

def test_real_worker_entry_via_owned_parent_and_finalizer(tmp_path):
    output=tmp_path/'full';s=g.parent.Supervisor(output,budget=25,work=22,cleanup=24)
    try:
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
        s.execute([sys.executable,'-B',g.__file__,'cpu-mock-worker','--output',str(output),'--started',str(time.monotonic())],'worker',env=env,worker=True)
        result=g.finalize(s,output,s.started)
    finally:g.parent.settle_or_terminal(s);s.restore()
    assert result['BF16_GATE']=='GO' and result['GPU_BF16']=='NOT_TESTED' and result['execution_scope']=='CPU_MOCK_NOT_GPU'
    assert result['SUPERVISOR']=='PASS' and not s.owned
    assert json.loads((output/'WATCHDOG.json').read_text())['owned_remaining']==[]

def test_incomplete_summary_cannot_qualify():
    status={k:'PASS' for k in g.STAGES};status['BF16_GATE']='GO'
    result=g.reconcile(status,[],None,1,[],[])
    assert result['BF16_GATE']=='PARTIAL' and result['MEMORY']=='PARTIAL'

def test_first_numeric_error_not_overwritten():
    status=g.initial_status();status.update(BF16_GATE='NO-GO',GRADIENTS='FAIL',first_error={'phase':'GRADIENTS','message':'primary'})
    r=g.reconcile(status,[],{'message':'later telemetry'},3,[],[])
    assert r['BF16_GATE']=='NO-GO' and r['first_error']['message']=='primary'

@pytest.mark.parametrize('phase',['preparation','post-run'])
def test_phase_aware_cache_check(tmp_path,monkeypatch,phase):
    design=tmp_path/'design';design.mkdir();cache=tmp_path/'cache';cache.mkdir();source=tmp_path/'source';source.mkdir()
    (cache/'base').write_text('seed');(source/'base').write_text('seed')
    for file in ('SOURCE_SHA256.json','PRESERVED_FILES.json'):(design/file).write_text(json.dumps({'sha256':{}}))
    (design/'CACHE_SEED.json').write_text(json.dumps({'sha256':{'base':g.prep.sha(cache/'base')},'source_sha256':{'base':g.prep.sha(source/'base')},'source_cache':str(source)}))
    monkeypatch.setattr(g,'DESIGN',design);monkeypatch.setattr(g,'PRIVATE',cache)
    assert g.verify_frozen(phase)
    (cache/'new_JIT_file').write_text('new')
    if phase=='preparation':
        with pytest.raises(ValueError,match='membership'):g.verify_frozen(phase)
    else:assert g.verify_frozen(phase)
    (cache/'base').write_text('corrupt')
    with pytest.raises(ValueError,match='Hash'):g.verify_frozen(phase)

@pytest.mark.parametrize('filename',['WATCHDOG.json','SUMMARY.json'])
def test_actual_finalizer_snapshot_failure_demotes_all_go(tmp_path,monkeypatch,filename):
    output=tmp_path/'final';s=g.parent.Supervisor(output,budget=2,work=1,cleanup=1.7)
    original=g.legacy.snapshot
    def broken(path,data):
        if path.name==filename:raise OSError('Injected final snapshot failure')
        return original(path,data)
    monkeypatch.setattr(g.legacy,'snapshot',broken)
    monkeypatch.setattr(g,'reconcile',lambda *a,**kw:dict(BF16_GATE='GO',OVERALL_PRIMITIVE_GATE='GO',LOGGER_INTEGRATION='PASS'))
    try:r=g.finalize(s,output,s.started)
    finally:g.parent.settle_or_terminal(s);s.restore()
    assert r['BF16_GATE']=='NO-GO' and r['OVERALL_PRIMITIVE_GATE']=='PARTIAL'
    assert r['LOGGER_INTEGRATION']=='HARNESS_LOGGING_FAIL' and r['parent_first_error']
    assert 'FINALIZATION_FAILURE' in (output/'HARD_DEADLINE.jsonl').read_text()

def synthetic_approval(tmp_path,monkeypatch):
    design=tmp_path/'synthetic_design';design.mkdir();source=design/'SOURCE_SHA256.json';source.write_text('{}')
    review=design/'PRE_RUN_REVIEW.json';review.write_text(json.dumps({'status':'PASS_PRE_RUN','source_map_sha256':g.prep.sha(source)}))
    manifest=design/'EXECUTION_MANIFEST.json';manifest.write_text(json.dumps({'source_map_sha256':g.prep.sha(source),'pre_run_review_sha256':g.prep.sha(review)}))
    c=g.settings();a=dict(experiment=c['experiment'],decision='AUTHORIZE_ONE_GPU_CAMPAIGN',execution_manifest_sha256=g.prep.sha(manifest),max_campaigns=1,
        **{k:c[k] for k in ('budget_s','work_s','cleanup_s','max_additional_allocated_bytes','min_cuda_free_bytes')},owner_instruction='SYNTHETIC_CPU_TEST_ONLY_NOT_OWNER_APPROVAL')
    approval=tmp_path/'SYNTHETIC_CPU_TEST_ONLY.json';approval.write_text(json.dumps(a))
    monkeypatch.setattr(g,'DESIGN',design);monkeypatch.setattr(g,'settings',lambda:c)
    return approval,a

@pytest.mark.parametrize('key,value',[('budget_s',600),('execution_manifest_sha256','wrong'),('max_campaigns',2),('owner_instruction','')])
def test_exact_approval_binding(tmp_path,monkeypatch,key,value):
    path,a=synthetic_approval(tmp_path,monkeypatch);a[key]=value;path.write_text(json.dumps(a))
    with pytest.raises(PermissionError):g.verify_approval(path)
    assert not (tmp_path/'CAMPAIGN_CLAIM.json').exists()

def test_exact_source_review_binding(tmp_path,monkeypatch):
    path,a=synthetic_approval(tmp_path,monkeypatch)
    assert g.verify_approval(path)==a
    (g.DESIGN/'SOURCE_SHA256.json').write_text('{"changed":true}')
    with pytest.raises(PermissionError,match='Source-bound|source'):g.verify_approval(path)

def test_consumed_new_claim_refuses_without_worker(tmp_path,monkeypatch):
    result=tmp_path/'synthetic_result';result.mkdir();claim=result/'CAMPAIGN_CLAIM.json';claim.write_text('synthetic consumed')
    monkeypatch.setattr(g,'RESULT',result);monkeypatch.setattr(g,'verify_approval',lambda _:dict(CPU_ONLY=True))
    with pytest.raises(FileExistsError,match='Consumed'):g.run((result/'run001').resolve(),None)
    assert claim.read_text()=='synthetic consumed' and not (result/'run001').exists()
