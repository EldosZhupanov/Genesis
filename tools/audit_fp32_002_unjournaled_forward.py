"""Post-run forensic CPU audit of the file saved before gate002 logger failure.

Does not backfill the original journal or turn this file into preregistered data.
"""
from pathlib import Path
import json
import os
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
os.environ['CUDA_VISIBLE_DEVICES']=''
from tools import foundation_fp32_backward002 as gate


def audit():
    import torch
    from genesis.foundation_gdn import scan,triangular_chunk
    torch.set_num_threads(2)
    result=gate.RESULT;run=result/'run001';raw=gate.base.read(result/'RAW_SHA256.json')['sha256']
    gate.base.cache_audit.verify_manifest(raw)
    name='witnesses/fp32_T64_unit_nonzero/repeat0/forward.pt';p=run/name
    data=torch.load(p,map_location='cpu',weights_only=True)
    fixture=torch.load(gate.base.EXP/'preflight/fp32_T64_unit_nonzero.pt',map_location='cpu',weights_only=True)
    xs=[x.double() for x in fixture['inputs']]
    with torch.no_grad():a,b=scan(*xs);c,d=triangular_chunk(*xs,chunk_size=16)
    checks={}
    for label,actual,expected in [('scan_output',data['output'],a),('scan_state',data['state'],b),('triangular_output',data['output'],c),('triangular_state',data['state'],d)]:
        assert actual.dtype==torch.float32
        checks[label]=gate.base.common.compare(actual,expected,gate.settings()['tolerances']['fp32']['chunk'])
        assert checks[label]['pass_'],(label,checks[label])
    assert not torch.cuda.is_initialized()
    return dict(audit='PASS',scope='Post-freeze CPUforensics ofoneunjournaledforwardfile; notgradientqualification',path=str(p.relative_to(ROOT)),
                sha256=gate.base.sha(p),journaled=False,backward_tested=False,checks=checks)

if __name__=='__main__':print(json.dumps(audit(),indent=2))
