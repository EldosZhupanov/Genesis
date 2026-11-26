"""Run in a fresh stdlib-only process, separate from all Torch tests."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import pytest
from tools.foundation_model_supervisor004 import ModelSupervisor004


def cmd(source):return [sys.executable,'-c',source]


def finish(s):
    try:s.finish(restore=False)
    finally:s.restore()
    assert not s.owned and not s.cleanup_errors


def test_two_distinct_workers_and_no_third(tmp_path):
    assert 'torch' not in sys.modules
    s=ModelSupervisor004(tmp_path/'run',budget=5,work=3,cleanup=4)
    try:
        for arm in ['A','B']:s.execute_model(arm,cmd('print("readable")'))
        assert s.model_completions==['A','B']
        with pytest.raises(RuntimeError):s.execute_model('A',cmd('raise RuntimeError("retry")'))
        assert len(list((tmp_path/'run').glob('*.stdout')))==2
    finally:finish(s)


def test_error_stops_before_B_retains_stdout_and_traceback(tmp_path):
    s=ModelSupervisor004(tmp_path/'run',budget=5,work=3,cleanup=4)
    try:
        with pytest.raises(RuntimeError):s.execute_model('A',cmd('print("first",flush=True);raise ValueError("primary")'))
        with pytest.raises(RuntimeError):s.execute_model('B',cmd('print("must not run")'))
        assert 'primary' in (tmp_path/'run/001_model_A.stderr').read_text()
        assert 'first' in (tmp_path/'run/001_model_A.stdout').read_text()
        assert s.model_attempts==['A']
    finally:finish(s)


def test_delayed_parent_observation_uses_absolute_deadline(tmp_path):
    started=time.monotonic();s=ModelSupervisor004(tmp_path/'run',budget=2,work=.25,cleanup=1.5)
    try:
        with pytest.raises(TimeoutError):s.execute_model('A',cmd('print("early",flush=True)'),parent_delay=.5)
        assert s.model_completions==[] and time.monotonic()-started<2
    finally:finish(s)


def test_owned_descendant_only_cleanup(tmp_path):
    unrelated=subprocess.Popen(cmd('import time;time.sleep(4)'))
    s=ModelSupervisor004(tmp_path/'run',budget=2,work=.3,cleanup=1.5)
    try:
        source='import os,time; p=os.fork(); time.sleep(4)'
        with pytest.raises(TimeoutError):s.execute_model('A',cmd(source))
        assert unrelated.poll() is None
    finally:
        finish(s);unrelated.terminate();unrelated.wait(timeout=2)


def test_no_reordered_arm(tmp_path):
    s=ModelSupervisor004(tmp_path/'run',budget=2,work=1,cleanup=1.5)
    try:
        with pytest.raises(RuntimeError):s.execute_model('B',cmd('pass'))
        assert s.model_attempts==[] and not s.owned
    finally:finish(s)
