"""CPU-only sequential bounded orchestration. Not a GPU campaign supervisor."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.model_precision001 import OUT,DESIGN,read,sha,write


def execute(argv,path,deadline):
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','PYTHONDONTWRITEBYTECODE':'1'}
    timeout=min(120,deadline-time.monotonic()-5)
    if timeout<=0:raise TimeoutError('CPU stage deadline')
    with path.with_suffix('.stdout').open('xb') as stdout,path.with_suffix('.stderr').open('xb') as stderr:
        p=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=stdout,stderr=stderr,start_new_session=True)
        try:
            p.wait(timeout=timeout)
            if p.returncode:raise RuntimeError('CPU worker exit '+str(p.returncode)+': '+str(path))
        finally:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=2)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=2)


def main(phase):
    config=read(DESIGN/'CONFIG.json');started=time.monotonic()
    if phase=='trace':
        output=OUT/'fp32_trace_run001'
        if output.exists():raise FileExistsError(output)
        execute([sys.executable,'-B','tools/model_precision001_trace.py',str(output)],OUT/'TRACE_RUN001',started+300)
        return
    folder=OUT/(phase+'_run001');folder.mkdir(exist_ok=False)
    budget=1200 if phase=='exploratory' else 300
    deadline=started+budget;record=dict(phase=phase,CPU_ONLY=True,status='INCOMPLETE',started_utc=datetime.now(timezone.utc).isoformat(),config_sha256=sha(DESIGN/'CONFIG.json'),cells=[])
    def cell(family,policy,fixture='exploratory'):
        output=folder/(family+'_'+policy+'_'+fixture+'.json')
        execute([sys.executable,'-B','tools/model_precision001.py','--family',family,'--policy',policy,'--fixture',fixture,'--output',str(output)],output,deadline)
        r=read(output);record['cells'].append(dict(path=str(output.relative_to(ROOT)),sha256=sha(output),score=r['score']))
        return r
    try:
        if phase=='exploratory':
            cell('A','P0');rows=[cell('B',p) for p in config['policies']]
            p0=rows[0];eligible=[r for r in rows[1:] if r['score']<=.8*p0['score'] and r['logits']['relative_l2']<=p0['logits']['relative_l2'] and max(v['relative_l2'] for v in r['gradients'].values())<=max(v['relative_l2'] for v in p0['gradients'].values())]
            eligible.sort(key=lambda r:(r['score'],r['policy']));islands=set();chosen=[]
            for r in eligible:
                if islands.isdisjoint(r['islands']):
                    islands.update(r['islands']);chosen.append(r['policy'])
                    if len(chosen)==2:break
            write(OUT/'P8_PLAN.json',dict(islands=sorted(islands),selected_single_policies=chosen,eligible_scores={r['policy']:r['score'] for r in eligible},config_sha256=sha(DESIGN/'CONFIG.json')))
            rows.append(cell('B','P8'))
            best=min(rows,key=lambda r:(r['score'],r['policy']))
            write(OUT/'SELECTION.json',dict(policy=best['policy'],islands=best['islands'],exploratory_score=best['score'],exploratory_targets_met=best['research_targets_met'],config_sha256=sha(DESIGN/'CONFIG.json'),
                before_confirmation=True,source_results_sha256={r['policy']:sha(folder/('B_'+r['policy']+'_exploratory.json')) for r in rows}))
        elif phase=='confirmation':
            selection=read(OUT/'SELECTION.json')
            record['selection_sha256']=sha(OUT/'SELECTION.json')
            for fixture in ['confirmation_17','confirmation_33']:cell('B',selection['policy'],fixture)
        record['status']='COMPLETED'
    except BaseException as e:
        import traceback
        record.update(status='FAILED',first_error=dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc()))
        raise
    finally:
        record.update(wall_s=time.monotonic()-started,ended_utc=datetime.now(timezone.utc).isoformat())
        write(folder/'RUN.json',record)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['trace','exploratory','confirmation']);main(p.parse_args().phase)
