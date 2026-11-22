"""Prospective CPU-verified logger repair, NOT installed in frozen GPU gate002.

No GPU launcher, no Torch import. Routing is positional-only; payload path is legal.
"""
import json
import os
import time


def append(event_file,event_source,event_stage,/,**payload):
    reserved={'source','stage','monotonic_ns','pid'} & payload.keys()
    if reserved:raise ValueError('Reserved event envelope keys: '+','.join(sorted(reserved)))
    record=dict(source=event_source,stage=event_stage,monotonic_ns=time.monotonic_ns(),pid=os.getpid(),**payload)
    with event_file.open('a') as stream:
        stream.write(json.dumps(record,sort_keys=True)+'\n');stream.flush();os.fsync(stream.fileno())
    return record
