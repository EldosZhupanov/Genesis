"""Post-hoc descriptive partitions; never selects a model or changes verdicts."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def summarize(rows):
    counts = defaultdict(lambda: [0, 0])
    for row in rows:
        ex = row['example']
        for q, prediction in zip(ex['queries'], row['predictions'], strict=True):
            if ex['tag'] == 'overwrite':
                name = 'overwrite_' + ('changed_key' if q['overwritten'] else 'untouched_key')
            elif ex['tag'] in ('new_bindings', 'values'):
                held = (q['key'] - 3) % 4 == (q['target'] - 131) % 4
                name = ex['tag'] + ('_held_binding' if held else '_seen_binding')
            else:
                continue
            counts[name][0] += prediction == q['target']
            counts[name][1] += 1
    return {name: dict(correct=c, total=n, accuracy=c / n) for name, (c, n) in counts.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('predictions', type=Path)
    args = parser.parse_args()
    raw = args.predictions.read_bytes()
    print(json.dumps(dict(status='POST_HOC_DESCRIPTIVE_NOT_NEW_PRIMARY_ENDPOINT',
                          input_sha256=hashlib.sha256(raw).hexdigest(),
                          script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                          groups=summarize(json.loads(raw))), indent=2))
