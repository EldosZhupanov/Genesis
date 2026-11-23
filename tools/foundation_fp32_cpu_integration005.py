"""Fresh stdlib parent exercising the actual005 entrypoint with CPU mocks only."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from tools import foundation_fp32_backward005 as gate


def run(output, fault=None):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or any(n in sys.modules for n in ('torch', 'fla', 'triton')):
        raise RuntimeError('Fresh stdlib-only CPU parent required')
    started = time.monotonic()
    s = gate.Supervisor(output, budget=90, work=75, cleanup=82)
    status = None
    env = {**os.environ, 'GENESIS_FP32_PARENT_PID': str(os.getpid()), 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'}
    if fault:
        env['GENESIS_CPU_MOCK_FAULT'] = fault
    try:
        s.execute([sys.executable, '-B', gate.__file__, 'cpu-mock-worker', '--output', str(output),
                   '--started', str(started)], 'worker', env=env, worker=True)
    except BaseException as error:
        s.fail(error)
    finally:
        try:
            status = gate.finalize(s, output, started)
            status.update(execution_scope='CPU_MOCK_NOT_GPU', owned_remaining=sorted(s.owned))
            gate.legacy.snapshot(output / 'SUMMARY.json', status)
        finally:
            gate.settle_or_terminal(s)
            s.restore()
    print(json.dumps(status, indent=2))
    return 0 if status['FP32_GATE'] == 'GO' else 2


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--fault', choices=['save', 'journal'])
    args = p.parse_args()
    raise SystemExit(run(args.output.resolve(), args.fault))
