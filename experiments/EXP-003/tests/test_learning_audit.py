"""Post-run CPU replay audit checks, separate from frozen pre-run tests."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import audit_learning
import graph_design as gd


def test_independent_cpu_replay_parser():
    ex=gd.evaluation_data(*gd.constructions(),seed=42008)['overwrite_unseen'][0]
    assert len(audit_learning.answers(ex)[1])==2
    ex['queries'][0]['target']+=1
    with pytest.raises(AssertionError):audit_learning.answers(ex)
