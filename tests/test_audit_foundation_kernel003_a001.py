"""CPU/stdlib only; audit rejects a falsely promoted GPU result."""
import json
from pathlib import Path
import shutil
import pytest

from tools.audit_foundation_kernel003_a001 import ROOT,audit


def test_retained_partial_has_no_substituted_gpu_measurements():
    report=audit()
    assert report['gpu_operator_cases']==0 and report['CUDA_free_bytes'] is None
    assert report['kernel_latency'] is None and report['compilation_time'] is None
    assert report['external_gpu']['memory.free']=='5920'


def test_reject_false_go(tmp_path):
    source=ROOT/'results/foundation_kernel_003/A001/run001'
    for name in ('metadata.json','SUMMARY.json','WATCHDOG.json','parent.jsonl'):
        shutil.copyfile(source/name,tmp_path/name)
    p=tmp_path/'SUMMARY.json';data=json.loads(p.read_text());data['OVERALL_KERNEL_GATE']='GO'
    p.write_text(json.dumps(data))
    with pytest.raises(AssertionError):audit(tmp_path)
