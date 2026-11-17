"""Read-only deterministic analysis of gate records, including incomplete runs."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import statistics


def analyze(path):
    journal=[json.loads(line) for line in (path/'journal.jsonl').read_text().splitlines() if line.strip()]
    rows=[x for x in journal if x['kind']=='measurement']
    checks=[x for x in journal if x['kind']=='comparison']
    diagnostic=[x for x in journal if x['kind']=='optimizer_diagnostic']
    summary=json.loads((path/'SUMMARY.json').read_text());watch=json.loads((path/'WATCHDOG.json').read_text())
    errors=[]
    for row in rows:
        for name in ('prefill','decode8'):
            raw=row[name]['wall_ms']
            if len(raw)!=3 or not all(math.isfinite(t) and t>0 for t in raw):errors.append('Invalid timingvector')
            if abs(statistics.median(raw)-row[name]['median_wall_ms'])>1e-9:errors.append('Median mismatch')
            if abs(max(raw)/min(raw)-row[name]['ratio'])>1e-9:errors.append('Ratio mismatch')
        if row['peak_allocated_bytes']>4608*2**20:errors.append('Peak memory exceeded')
    for x in checks:
        relative=x['nrmse']<=x['relative_limit'] if x['reference_rms']>=1e-6 else x['max_abs']<=1e-5
        passed=x['finite'] and relative and x['max_abs']<=x['absolute_limit']
        if (x['status']=='PASS')!=passed:errors.append('Recorded numerical decision mismatch')
    pairs=[]
    for T in (128,512,1024,2048,4096):
        for batch in (1,2):
            arms={r['family']:r for r in rows if r['T']==T and r['batch']==batch}
            if set(arms)!={'A','B'}:continue
            a,b=arms['A'],arms['B']
            pairs.append({'T':T,'batch':batch,
                          'A_prefill_ms':a['prefill']['median_wall_ms'],'B_prefill_ms':b['prefill']['median_wall_ms'],
                          'A_decode_ms_per_token':a['decode_ms_per_token'],'B_decode_ms_per_token':b['decode_ms_per_token'],
                          'B_over_A_prefill_latency':b['prefill']['median_wall_ms']/a['prefill']['median_wall_ms'],
                          'B_over_A_decode_latency':b['decode_ms_per_token']/a['decode_ms_per_token'],
                          'A_peak_MiB':a['peak_allocated_bytes']/2**20,'B_peak_MiB':b['peak_allocated_bytes']/2**20})
    if summary['engineering']=='GO':
        if not checks or any(x['status']!='PASS' for x in checks) or summary['errors']:errors.append('GO with failed/missing checks')
        if len(rows)!=20 or len(pairs)!=10 or len(diagnostic)!=2 or {x['family'] for x in diagnostic}!={'A','B'} or any(x['optimizer_updates']!=1 for x in diagnostic):errors.append('GO with missing planned cells')
        if any(x['prefill']['ratio']>2 or x['decode8']['ratio']>2 for x in rows):errors.append('GO with unstabletiming')
        if summary['elapsed_s']>600 or watch['SIGKILL']:errors.append('GO beyondbudget')
    return {'summary':summary,'recomputed_timing_rows':len(rows),'paired_cells':pairs,
            'comparisons':len(checks),'optimizer_diagnostics':diagnostic,
            'audit_errors':errors,'audit':'PASS' if not errors else 'FAIL',
            'interpretation':'Descriptive untrained eager prototypes;not modelquality/energy/architecture-only speed evidence',
            'failed_or_incomplete_measurements_are_not_excluded':True}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args()
    print(json.dumps(analyze(a.run),indent=2,sort_keys=True))
