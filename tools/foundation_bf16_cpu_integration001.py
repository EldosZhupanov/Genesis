"""Persist owned full-entrypoint CPU integration, no GPU authorization/claim."""
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from tools import foundation_bf16_001 as g

def run(output):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU mock only')
    output=Path(output).resolve()
    if not output.is_relative_to(g.RESULT/'preparation') or output.exists():raise ValueError('New preparation output only')
    started=time.monotonic();s=g.parent.Supervisor(output,budget=30,work=26,cleanup=29)
    result=None
    try:
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','PYTHONDONTWRITEBYTECODE':'1'}
        s.execute([sys.executable,'-B',g.__file__,'cpu-mock-worker','--output',str(output),'--started',str(started)],'worker',env=env,worker=True)
    except BaseException as e:s.fail(e)
    finally:
        try:result=g.finalize(s,output,started)
        finally:g.parent.settle_or_terminal(s);s.restore()
    assert result['BF16_GATE']=='GO' and result['GPU_BF16']=='NOT_TESTED' and result['SUPERVISOR']=='PASS'
    assert result['execution_scope']=='CPU_MOCK_NOT_GPU' and not s.owned
    (output/'CPU_SOURCE_HASHES.json').write_text(json.dumps({str(p.relative_to(ROOT)):g.prep.sha(p) for p in [Path(__file__),Path(g.__file__),ROOT/'tools/foundation_bf16_mock001.py',g.DESIGN/'CONFIG.json']},indent=2)+'\n')
    print(json.dumps(result,indent=2));return 0
if __name__=='__main__':raise SystemExit(run(Path(sys.argv[1])))
