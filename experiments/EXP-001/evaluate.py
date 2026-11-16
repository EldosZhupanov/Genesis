"""Recompute labels/metrics and optionally replay every saved checkpoint prediction."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import torch
from genesis.experiment_metrics import summarize, audit_example
from genesis.memory_models import MemoryLM, ModelConfig


def audit(directory, replay_device=None):
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text())
    result = json.loads((directory / "result.json").read_text())
    config = metadata["config"]
    root = Path(__file__).resolve().parents[2]
    for filename, expected in metadata["source_sha256"].items():
        if hashlib.sha256((root / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Evaluated source changed: {filename}")
    corpus = json.loads((directory / "corpus.json").read_text())
    split_hashes = {}
    for split in ("train", "validation", "test"):
        hashes = []
        for ex in corpus[split]:
            audit_example(ex, config["task"])
            digest = hashlib.sha256(json.dumps(ex["tokens"], separators=(",", ":")).encode()).hexdigest()
            if digest != ex["sha256"]:
                raise ValueError("Corpus hash mismatch")
            hashes.append(digest)
        if len(set(hashes)) != len(hashes):
            raise ValueError("Duplicate samples")
        split_hashes[split] = set(hashes)
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if split_hashes[a] & split_hashes[b]:
            raise ValueError("Split overlap")
    checked_queries = replayed = 0
    summaries = {}
    for family, record in result["records"].items():
        if record["status"] != "COMPLETE":
            raise ValueError(f"Incomplete family: {family}")
        checkpoint = directory / f"{family}.pt"
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != record["checkpoint_sha256"]:
            raise ValueError("Checkpoint digest mismatch")
        rows = json.loads((directory / f"{family}_predictions.json").read_text())
        if [row["example"] for row in rows] != corpus["test"]:
            raise ValueError("Models evaluated different data/order")
        summary = summarize(rows, config["task"])
        if summary != record["metrics"]:
            raise ValueError("Saved metrics mismatch independent recomputation")
        summaries[family] = summary
        checked_queries += sum(len(row["predictions"]) for row in rows)
        if replay_device is not None:
            torch.set_num_threads(2)
            saved = torch.load(checkpoint, map_location=replay_device, weights_only=True)
            model = MemoryLM(ModelConfig(**saved["config"])).to(replay_device).eval()
            model.load_state_dict(saved["model"])
            with torch.inference_mode():
                for row in rows:
                    logits, _, _ = model(torch.tensor([row["example"]["tokens"]], device=replay_device))
                    positions = [q["position"] for q in row["example"]["queries"]]
                    actual = logits[0, positions].argmax(-1).cpu().tolist()
                    if actual != row["predictions"]:
                        raise ValueError("Checkpoint prediction mismatch")
                    replayed += len(actual)
            del model
        if family == "hybrid":
            for mode, lesion in record["lesions"].items():
                lesion_rows = json.loads((directory / f"hybrid_lesion_{mode}.json").read_text())
                if summarize(lesion_rows, config["task"]) != lesion["metrics"]:
                    raise ValueError("Lesion metrics mismatch")
    return {"audit": "PASS", "checked_queries": checked_queries, "replayed_predictions": replayed,
            "replay_device": replay_device, "metrics": summaries,
            "limits": "Same-repository independent label parser and checkpoint replay, not external peer review"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    parser.add_argument("--replay-device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    start = time.perf_counter()
    report = audit(args.directory, args.replay_device)
    report["audit_wall_seconds"] = time.perf_counter() - start
    print(json.dumps(report, indent=2))
