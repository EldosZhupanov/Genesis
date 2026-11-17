import json

from tools.analyze_foundation_gate import analyze


def test_validly_retained_numerical_failure_does_not_become_data_audit_failure(tmp_path):
    check={'kind':'comparison','reference_rms':1.,'nrmse':.03,'max_abs':.02,
           'relative_limit':.025,'absolute_limit':.1,'finite':True,'status':'FAIL'}
    (tmp_path/'journal.jsonl').write_text(json.dumps(check)+'\n')
    (tmp_path/'SUMMARY.json').write_text(json.dumps({'engineering':'NO-GO','status':'FAILED'}))
    (tmp_path/'WATCHDOG.json').write_text(json.dumps({'SIGKILL':False}))
    assert analyze(tmp_path)['audit']=='PASS'
    check['status']='PASS'
    (tmp_path/'journal.jsonl').write_text(json.dumps(check)+'\n')
    assert 'Recorded numerical decision mismatch' in analyze(tmp_path)['audit_errors']


def test_no_go_required_when_planned_measurements_missing(tmp_path):
    (tmp_path/'journal.jsonl').write_text('')
    (tmp_path/'SUMMARY.json').write_text(json.dumps({'engineering':'GO','status':'COMPLETED','elapsed_s':1,'errors':[]}))
    (tmp_path/'WATCHDOG.json').write_text(json.dumps({'SIGKILL':False}))
    result=analyze(tmp_path)
    assert result['audit']=='FAIL'
    assert 'GO with missing planned cells' in result['audit_errors']
