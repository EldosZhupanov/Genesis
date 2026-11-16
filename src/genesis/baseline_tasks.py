"""EXP-002 data and interventions; the EXP-001 token convention is unchanged."""
from __future__ import annotations

import copy
import hashlib
import json
import random
from .experiment_metrics import oracle

KEY, VALUE, NOISE, VOCAB = 3, 131, 259, 275


def digest(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def rng_for(seed, split, index):
    raw = f"exp002-v1:{seed}:{split}:{index}".encode()
    return random.Random(int.from_bytes(hashlib.sha256(raw).digest(), "little"))


def encode(writes, queries, length, rng, **meta):
    tokens, memory, positions, counts = [], {}, {}, {}
    for k, v in writes:
        tokens += [1, k, v]
        memory[k], positions[k] = v, len(tokens) - 1
        counts[k] = counts.get(k, 0) + 1
    padding = length - len(tokens) - 2 * len(queries)
    if padding < 0:
        raise ValueError("Infeasible task")
    tokens += [rng.randrange(NOISE, VOCAB) for _ in range(padding)]
    records = []
    for k in queries:
        tokens += [2, k]
        records.append(dict(position=len(tokens)-1, key=k, target=memory[k],
                            distance=len(tokens)-1-positions[k], overwritten=counts[k]>1))
    return dict(tokens=tokens, queries=records, length=length, sha256=digest(tokens), **meta)


def check_example(ex):
    checked = oracle(ex['tokens'])
    assert ex['sha256'] == digest(ex['tokens'])
    assert ex['length'] == len(ex['tokens'])
    assert len(checked) == len(ex['queries'])
    for a, b in zip(ex['queries'], checked, strict=True):
        assert all(a[k] == b[k] for k in ('position', 'key', 'target', 'distance', 'overwritten'))
        assert ex['tokens'][a['position']-1:a['position']+1] == [2, a['key']]
    return checked


def sample(seed, split, index, *, keys=4, values=4, associations=2, length=32,
           held_binding=False, tag='base'):
    if not 2 <= associations <= min(keys, values, 128) or not keys <= 128 or not values <= 128:
        raise ValueError("Invalid task dimensions")
    rng = rng_for(seed, split, index)
    ks = rng.sample(range(KEY, KEY+keys), associations)
    for _ in range(10000):
        vs = rng.sample(range(VALUE, VALUE+values), associations)
        held = [k for k, v in zip(ks, vs) if (k-KEY) % 4 == (v-VALUE) % 4]
        if (bool(held) if held_binding else not held):
            break
    else:
        raise ValueError("No admissible assignment")
    queries = rng.sample(ks, 2)
    if held_binding:
        queries[0] = rng.choice(held)
        queries[1] = rng.choice([k for k in ks if k != queries[0]])
    ex = encode(list(zip(ks, vs)), queries, length, rng, split=split, index=index,
                tag=tag, active_keys=keys, active_values=values, associations=associations)
    check_example(ex)
    return ex


def relabel(ex, tokens, tag):
    out = copy.deepcopy(ex)
    out.update(tokens=tokens, sha256=digest(tokens), tag=tag, parent_hash=ex['sha256'])
    out['queries'] = [{k: q[k] for k in ('position','key','target','distance','overwritten')}
                      for q in oracle(tokens)]
    check_example(out)
    return out


def intervene(ex, kind):
    tokens = ex['tokens'].copy()
    writes = []
    i = 0
    while tokens[i] == 1:
        writes.append((tokens[i+1], tokens[i+2])); i += 3
    if kind == 'query':
        old = ex['queries'][-1]
        memory = dict(writes)
        key = next(k for k, v in memory.items() if v != old['target'])
        tokens[old['position']] = key
    elif kind == 'values':
        # Base controls have unique keys/values and no overwrite.
        assert len(dict(writes)) == len(writes)
        vals = [v for k, v in writes]
        for j in range(len(writes)):
            tokens[3*j+2] = vals[(j+1) % len(vals)]
    elif kind == 'order':
        assert len(dict(writes)) == len(writes)
        tokens[:i] = [v for k, val in reversed(writes) for v in (1,k,val)]
    elif kind == 'overwrite':
        k, old = ex['queries'][-1]['key'], ex['queries'][-1]['target']
        new = VALUE + ((old-VALUE+1) % ex['active_values'])
        assert all(t >= NOISE for t in tokens[i:i+3])
        tokens = tokens[:i] + [1,k,new] + tokens[i+3:]
    else:
        raise ValueError(kind)
    return relabel(ex, tokens, kind)


def tiny_data(seed=22001):
    patterns = [(0,1),(1,2),(2,3),(3,0),(1,0),(2,1),(3,2),(0,3)]
    rows = []
    for i, (a,b) in enumerate(patterns):
        ex = encode([(KEY,VALUE+a),(KEY+1,VALUE+b)], [KEY], 32,
                    rng_for(seed,'tiny',i), split='tiny',index=2*i,tag='tiny',
                    active_keys=2,active_values=4,associations=2)
        rows += [ex, intervene(ex,'query')]
    assert len({ex['sha256'] for ex in rows}) == 16
    for ex in rows: check_example(ex)
    return rows


def candidate_configs():
    base = dict(lr=.001,steps=1000,pool_size=1024,supervision=2,
                curriculum=False,length=32,keys=4,values=4)
    variants = [('base',{}),('lr_low',dict(lr=.0003)),('lr_high',dict(lr=.003)),
                ('steps',dict(steps=2000)),('pool',dict(pool_size=128)),
                ('density',dict(supervision=1)),('curriculum',dict(curriculum=True)),
                ('length',dict(length=64)),('keys',dict(keys=128)),('values',dict(values=128))]
    return [dict(id=name,**(base | changes)) for name,changes in variants]


def pool(seed, split, cfg, associations=2):
    return [sample(seed,split,i,keys=cfg['keys'],values=cfg['values'],
                   length=cfg['length'],associations=associations) for i in range(cfg['pool_size'])]


def validation(seed, split):
    return [sample(seed,split,i+10000*a,associations=a,tag=f'primary_A{a}')
            for a in (2,4) for i in range(64)]


def sealed_test(seed):
    base = validation(seed,'final_test')
    anchors = [ex for ex in base if ex['associations'] == 2]
    controls = [intervene(ex,kind) for kind in ('query','values','order','overwrite') for ex in anchors]
    extra = []
    for tag, kwargs in [('new_bindings',dict(held_binding=True)),('long',dict(length=64)),
                        ('keys128',dict(keys=128)),('values128',dict(values=128))]:
        for i in range(64):
            a = 2 if tag.endswith('128') else (2,4)[i%2]
            extra.append(sample(seed,'final_'+tag,i,associations=a,tag=tag,**kwargs))
    rows = base + controls + extra
    assert len(rows) == 640
    assert len({ex['sha256'] for ex in rows}) == len(rows)
    return rows


def assert_disjoint(*datasets):
    seen = set()
    for data in datasets:
        hs = [ex['sha256'] for ex in data]
        if len(set(hs)) != len(hs) or seen.intersection(hs):
            raise ValueError("Exact content overlap")
        seen.update(hs)
