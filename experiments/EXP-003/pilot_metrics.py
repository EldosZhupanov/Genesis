"""Independent token parser and descriptive paired metrics. No torch dependency."""
from collections import Counter, defaultdict
import math


def parse(example):
    """Reconstruct answers directly from serialized grammar, never trust labels."""
    x, latest, result, i = example['tokens'], {}, [], 0
    while i < len(x):
        if x[i] == 1:
            k, v = x[i + 1:i + 3]
            assert 3 <= k <= 7 and 131 <= v <= 135
            latest[k] = (v, i + 2)
            i += 3
        elif x[i] == 2:
            k = x[i + 1]
            v, p = latest[k]
            result.append({'position': i + 1, 'key': k, 'target': v, 'distance': i + 1 - p})
            i += 2
        else:
            assert 259 <= x[i] <= 274
            i += 1
    assert [{k: q[k] for k in ('position', 'key', 'target')} for q in result] == example['queries']
    return latest, result


def baseline_modes(training):
    values, perkey = Counter(), defaultdict(Counter)
    for ex in training:
        for q in parse(ex)[1]:
            values[q['target']] += 1
            perkey[q['key']][q['target']] += 1
    mode = lambda c: min(c, key=lambda v: (-c[v], v))
    return mode(values), {k: mode(v) for k, v in perkey.items()}


def accuracy(data, predictions, training):
    assert len(data) == len(predictions) and data
    constant, keymode = baseline_modes(training)
    counts = Counter()
    perkey=defaultdict(lambda:dict(correct=0,total=0))
    for ex, row in zip(data, predictions, strict=True):
        assert row['sha256'] == ex['sha256']
        qs = parse(ex)[1]
        assert len(row['predictions']) == len(qs)
        correct = []
        for q, p in zip(qs, row['predictions'], strict=True):
            counts['total'] += 1
            counts['correct'] += p == q['target']
            counts['constant_correct'] += constant == q['target']
            counts['key_only_correct'] += keymode[q['key']] == q['target']
            perkey[q['key']]['total']+=1
            perkey[q['key']]['correct']+=p==q['target']
            correct.append(p == q['target'])
        counts['sequences'] += 1
        counts['exact_sequences'] += all(correct)
    return dict(counts, accuracy=counts['correct']/counts['total'],
                constant_accuracy=counts['constant_correct']/counts['total'],
                key_only_accuracy=counts['key_only_correct']/counts['total'], chance=.2,
                dictionary_accuracy=1., sequence_exact=counts['exact_sequences']/counts['sequences'],
                per_key={str(k):dict(v,accuracy=v['correct']/v['total']) for k,v in sorted(perkey.items())})


def pair_metrics(data, predictions):
    groups = defaultdict(list)
    pair_keys = {}
    for ex, row in zip(data, predictions, strict=True):
        assert ex['sha256'] == row['sha256']
        qs = parse(ex)[1]
        focus = next(i for i, q in enumerate(qs) if q['key'] == ex['focus_key']) if 'focus_key' in ex else 0
        groups[ex['pair_id']].append((row['predictions'][focus], qs[focus]['target']))
        pair_keys.setdefault(ex['pair_id'],qs[focus]['key'])
    both, changed = 0, 0
    perkey=defaultdict(lambda:dict(pairs=0,both_correct=0,predictions_changed=0))
    for name,pair in groups.items():
        assert len(pair) == 2 and pair[0][1] != pair[1][1]
        both += all(p == y for p, y in pair)
        changed += pair[0][0] != pair[1][0]
        group=perkey[pair_keys[name]];group['pairs']+=1
        group['both_correct']+=all(p==y for p,y in pair)
        group['predictions_changed']+=pair[0][0]!=pair[1][0]
    assert groups
    return dict(pairs=len(groups), both_correct=both, both_correct_accuracy=both/len(groups),
                predictions_changed=changed, change_rate=changed/len(groups),
                per_first_focus_key={str(k):v for k,v in sorted(perkey.items())})


def qualification_report(bundle, predictions, cfg):
    train = bundle['qualification_train']
    train_scores = accuracy(train, predictions['train'], train)
    val = accuracy(bundle['qualification_validation'], predictions['validation'], train)
    query = pair_metrics(bundle['query_control'], predictions['query_control'])
    value = pair_metrics(bundle['value_control'], predictions['value_control'])
    passed = (train_scores['accuracy'] >= cfg['train_accuracy_gate'] and
              val['accuracy'] >= cfg['validation_accuracy_gate'] and
              query['both_correct_accuracy'] >= cfg['query_pair_gate'] and
              value['both_correct_accuracy'] >= cfg['value_pair_gate'] and
              val['accuracy'] - max(val['constant_accuracy'], val['key_only_accuracy']) >= .20)
    return dict(status='QUALIFIED' if passed else 'FAILED', train=train_scores,
                validation=val, query_control=query, value_control=value)


def paired_analysis(suites, predictions, training, specs, alpha=.05, threshold=.05):
    """Conditional bounds are over test noise, never model/initialization replications."""
    edges = [set(map(tuple, spec)) for spec in specs]
    common = edges[0] & edges[1]
    held = {(k, v) for k in range(5) for v in range(5)} - edges[0] - edges[1]
    lookup = suites['lookup']
    groups = [defaultdict(lambda: [0, 0]) for _ in range(2)]
    totals = Counter()
    cells = []
    for i, ex in enumerate(lookup):
        latest, qs = parse(ex)
        for j, q in enumerate(qs):
            edge = (q['key'] - 3, q['target'] - 131)
            if edge in held and all((k-3, v-131) in common for k, (v, _) in latest.items() if k != q['key']):
                cells.append((i, j, edge))
                totals[edge] += 1
                for arm in range(2):
                    row = predictions[arm]['lookup'][i]
                    assert row['sha256'] == ex['sha256']
                    groups[arm][edge][0] += row['predictions'][j] == q['target']
                    groups[arm][edge][1] += 1
    assert set(totals) == held and len(held) == 8
    masses = Counter()
    for i, _, edge in cells:
        masses[i] += 1/(8*totals[edge])
    eps = math.sqrt(2*math.log(2/alpha)*sum(w*w for w in masses.values()))
    results = []
    for arm in range(2):
        by_binding = {f'{k},{v}': {'correct': c, 'total': n, 'accuracy': c/n}
                      for (k, v), (c, n) in sorted(groups[arm].items())}
        macro = sum(x['accuracy'] for x in by_binding.values())/8
        constant, keymode = baseline_modes(training[arm])
        primary_baselines = dict(chance=.2, dictionary=1., constant=0., key_only=0., support_complement=0.)
        for _, _, (k, v) in cells:
            w = 1/(8*totals[k, v])
            primary_baselines['constant'] += w*(constant == 131+v)
            primary_baselines['key_only'] += w*(keymode[3+k] == 131+v)
            primary_baselines['support_complement'] += w/(5-sum(kk == k for kk, _ in edges[arm]))
        seen = Counter()
        distance = defaultdict(lambda: [0, 0])
        for ex, row in zip(lookup, predictions[arm]['lookup'], strict=True):
            _, qs = parse(ex)
            assert row['sha256'] == ex['sha256']
            for q, pred in zip(qs, row['predictions'], strict=True):
                edge = q['key']-3, q['target']-131
                for name, support in (('own_seen', edges[arm]), ('common_seen', common)):
                    if edge in support:
                        seen[name+'_total'] += 1
                        seen[name+'_correct'] += pred == q['target']
                distance[q['distance']][0] += pred == q['target']
                distance[q['distance']][1] += 1
        results.append(dict(primary_macro=macro, per_binding=by_binding, primary_baselines=primary_baselines,
                            primary_conditional_95=[max(0,macro-eps/2), min(1,macro+eps/2)],
                            lookup=accuracy(lookup,predictions[arm]['lookup'],training[arm]),
                            seen=dict(seen), distance={str(k): dict(correct=v[0],total=v[1]) for k,v in distance.items()},
                            counterfactual=pair_metrics(suites['unseen_counterfactual'],predictions[arm]['unseen_counterfactual']),
                            overwrite={name: accuracy(suites[name],predictions[arm][name],training[arm])
                                       for name in ('overwrite_seen','overwrite_unseen')}))
        for name in ('overwrite_seen','overwrite_unseen'):
            focus = [(ex,row) for ex,row in zip(suites[name],predictions[arm][name])]
            matches=[]
            for ex,row in focus:
                j=next(i for i,q in enumerate(parse(ex)[1]) if q['key']==ex['focus_key'])
                matches.append(row['predictions'][j] == ex['queries'][j]['target'])
            results[-1]['overwrite'][name]['overwritten_focus_accuracy']=sum(matches)/len(matches)
    gap = results[0]['primary_macro'] - results[1]['primary_macro']
    interval = [max(-1.,gap-eps),min(1.,gap+eps)]
    cf_gap = results[0]['counterfactual']['both_correct_accuracy']-results[1]['counterfactual']['both_correct_accuracy']
    observed = abs(gap) >= threshold and (interval[0]>0 or interval[1]<0) and gap*cf_gap>0
    effect = 'OBSERVED' if observed else ('NOT_OBSERVED' if abs(gap)<threshold else 'INCONCLUSIVE')
    return dict(arms=results, paired_difference=gap, conditional_noise_95=interval,
                conditional_bound_epsilon=eps, counterfactual_difference=cf_gap,
                topology_effect=effect, next_experiment='GO' if observed else 'NO-GO',
                primary_cells=len(cells), model_pairs=1, model_level_interval='NOT ESTIMABLE',
                robust_topology_effect='INCONCLUSIVE',
                uncertainty_scope='fixed trained pair/templates; independent procedural noise assumption; not seed robustness',
                directional_H1='local positive' if observed and gap>0 else ('local reversed' if observed else 'unsupported'))
