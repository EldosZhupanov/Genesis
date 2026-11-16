"""Independent grammar oracle and metric aggregation; no generator imports."""
from collections import defaultdict
import math


def oracle(tokens, keys=128, values=128, noise=16):
    value_start, noise_start = 3 + keys, 3 + keys + values
    last, first, positions, counts = {}, {}, {}, {}
    queries = []
    recent = None
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == 1:
            if i + 2 >= len(tokens):
                raise ValueError("Truncated WRITE")
            key, val = tokens[i + 1:i + 3]
            if not 3 <= key < value_start or not value_start <= val < noise_start:
                raise ValueError("Invalid binding")
            first.setdefault(key, val)
            last[key], positions[key] = val, i + 2
            counts[key], recent = counts.get(key, 0) + 1, val
            i += 3
        elif tok == 2:
            if i + 1 >= len(tokens) or tokens[i + 1] not in last:
                raise ValueError("Invalid QUERY")
            key = tokens[i + 1]
            queries.append({"position": i + 1, "key": key, "target": last[key],
                            "distance": i + 1 - positions[key], "overwritten": counts[key] > 1,
                            "first_write_prediction": first[key], "recent_write_prediction": recent})
            i += 2
        elif noise_start <= tok < noise_start + noise:
            i += 1
        else:
            raise ValueError("Invalid grammar token")
    if not queries:
        raise ValueError("No queries")
    return queries


def audit_example(example, task):
    checked = oracle(example["tokens"], task["keys"], task["values"], task["noise"])
    for supplied, independent in zip(example["queries"], checked, strict=True):
        if any(supplied[k] != independent[k] for k in supplied):
            raise ValueError("Generator/oracle mismatch")
    return checked


def summarize(rows, task):
    groups = defaultdict(lambda: [0, 0])
    sequence_correct = first_correct = recent_correct = total = 0
    for row in rows:
        independent = audit_example(row["example"], task)
        matches = []
        for prediction, q in zip(row["predictions"], independent, strict=True):
            correct = int(prediction == q["target"])
            matches.append(correct)
            first_correct += q["first_write_prediction"] == q["target"]
            recent_correct += q["recent_write_prediction"] == q["target"]
            total += 1
            distance = q["distance"]
            bucket = "<128" if distance < 128 else "128-511" if distance < 512 else "512-1023" if distance < 1024 else ">=1024"
            for name in ("all", f"length:{row['example']['length']}", f"associations:{row['example']['associations']}",
                         f"cell:{row['example']['length']}:{row['example']['associations']}:{row['example']['task']}",
                         f"distance:{bucket}", f"task:{row['example']['task']}", f"overwritten:{q['overwritten']}"):
                groups[name][0] += correct; groups[name][1] += 1
        sequence_correct += all(matches)
    return {"groups": {k: {"correct": v[0], "total": v[1], "accuracy": v[0] / v[1]} for k, v in sorted(groups.items())},
            "sequence_exact_match": {"correct": sequence_correct, "total": len(rows), "accuracy": sequence_correct / len(rows) if rows else None},
            "controls": {"dictionary_oracle_label_agreement": {"correct": total, "total": total, "accuracy": 1.0 if total else None},
                         "first_write_accuracy": first_correct / total if total else None,
                         "recent_write_value_accuracy": recent_correct / total if total else None,
                         "random_value_guess_expected": 1 / task["values"]}}
