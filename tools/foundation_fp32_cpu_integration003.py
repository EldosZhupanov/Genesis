"""Stdlib parent for actual003 entrypoint with CPU-mocked kernels, no campaign claim."""
import argparse
import json
import os
from pathlib import Path
import sys
from tools import foundation_fp32_backward003 as gate


def run(output,fault=None):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU-only environment required')
    if any(k in sys.modules for k in ('torch','fla','triton')):raise RuntimeError('Parent must remain stdlib-only')
    s=gate.Supervisor(output,budget=90,work=75,cleanup=82);status=None
    env={**os.environ,'GENESIS_FP32_PARENT_PID':str(os.getpid()),'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
    if fault:env['GENESIS_CPU_MOCK_FAULT']=fault
    try:
        s.execute([sys.executable,str(Path(gate.__file__)),'cpu-mock-worker','--output',str(output),'--started',str(s.started)],'worker',env=env,worker=True)
    except BaseException as error:s.fail(error)
    finally:
        elapsed=s.finish(restore=False)
        if (output/'WORKER_SUMMARY.json').exists():status=gate.base.read(output/'WORKER_SUMMARY.json')
        status=gate.reconcile(status,gate.events_at(output),s.first_error,elapsed,s.cleanup_errors,[])
        status['execution_scope']='CPU_MOCK_NOT_GPU';status['owned_remaining']=sorted(s.owned)
        gate.prior.original.write(output/'SUMMARY.json',status)
    s.restore();print(json.dumps(status,indent=2));return 0 if status['FP32_GATE']=='GO' else 2

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--fault',choices=['save','journal']);a=p.parse_args()
    raise SystemExit(run(a.output.resolve(),a.fault))
