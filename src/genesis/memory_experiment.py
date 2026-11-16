"""Bounded, seeded experiment orchestration. All models use the same corpus."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import traceback

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch.nn import functional as F
from .data_mqar import MQARConfig, minimum_length, sample, targets
from .experiment_metrics import audit_example, summarize
from .memory_models import FAMILIES, MemoryLM, ModelConfig, cache_bytes, matched_configs, parameter_count

ROOT = Path(__file__).resolve().parents[2]


def dump(path, content):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def memory(device):
    if device.type != "cuda":
        return {"allocated": None, "reserved": None, "peak_allocated": None, "peak_reserved": None}
    return {"allocated": torch.cuda.memory_allocated(device), "reserved": torch.cuda.memory_reserved(device),
            "peak_allocated": torch.cuda.max_memory_allocated(device), "peak_reserved": torch.cuda.max_memory_reserved(device)}


def reset_peak(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def model_cfgs(config):
    return matched_configs(config["target_parameters"], MQARConfig(**config["task"]).vocab_size,
                           config["width"], config["layers"], config["heads"], config["window"])


def build_corpus(config, include_test=True):
    task = MQARConfig(**config["task"])
    data = {"train": [], "validation": [], "test": [], "infeasible": []}
    for i in range(config["steps"] * config["batch_size"]):
        kind = ("delay", "overwrite")[i % 2]
        count = config["train_associations"][(i // 2) % len(config["train_associations"])]
        data["train"].append(sample(task, config["train_length"], count, kind, config["data_seed"], "train", i))
    for i in range(config["validation_examples"]):
        data["validation"].append(sample(task, config["train_length"], config["train_associations"][0],
                                         ("delay", "overwrite")[i % 2], config["data_seed"], "validation", i))
    if include_test:
        for length in config["eval_lengths"]:
            for associations in config["eval_associations"]:
                for kind in ("delay", "overwrite"):
                    if length < minimum_length(associations, task.queries, kind == "overwrite"):
                        data["infeasible"].append({"length": length, "associations": associations, "task": kind, "status": "INFEASIBLE"})
                        continue
                    for i in range(config["eval_examples_per_cell"]):
                        data["test"].append(sample(task, length, associations, kind, config["data_seed"], "test", i))
    hashes = {}
    for split in ("train", "validation", "test"):
        seen = set()
        for ex in data[split]:
            audit_example(ex, config["task"])
            h = ex["sha256"]
            if h in seen:
                raise ValueError(f"Duplicate content within {split}")
            seen.add(h)
        hashes[split] = seen
    if any(hashes[a] & hashes[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("Content overlap between splits")
    return data


def tensors(examples, device):
    return (torch.tensor([ex["tokens"] for ex in examples], device=device),
            torch.tensor([targets(ex) for ex in examples], device=device))


@torch.inference_mode()
def predict(model, examples, device, deadline, mode="learned"):
    rows, losses = [], []
    model.eval()
    reset_peak(device)
    baseline = memory(device)
    synchronize(device); start = time.perf_counter()
    for ex in examples:
        if time.perf_counter() >= deadline:
            raise TimeoutError("Evaluation budget exhausted")
        x, labels = tensors([ex], device)
        logits, cache, stats = model(x, mode=mode)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite eval logits")
        losses.append(float(F.cross_entropy(logits.flatten(0, 1), labels.flatten()).cpu()))
        positions = [q["position"] for q in ex["queries"]]
        predictions = logits[0, positions].argmax(-1).cpu().tolist()
        rows.append({"example": ex, "predictions": predictions,
                     "stats": {k: float(v.cpu()) for k, v in stats.items()}, "cache_bytes": cache_bytes(cache)})
        del logits, cache
    synchronize(device)
    return rows, {"seconds": time.perf_counter() - start, "loss": sum(losses) / len(losses) if losses else None,
                  "memory_before": baseline, "memory": memory(device), "examples": len(examples)}


@torch.inference_mode()
def performance(model, ex, device, config, deadline):
    model.eval()
    x = torch.tensor([ex["tokens"]], device=device)
    results = []
    for repetition in range(config["perf_repeats"] + 1):
        if time.perf_counter() >= deadline:
            raise TimeoutError("Timing budget exhausted")
        reset_peak(device)
        baseline = memory(device)
        synchronize(device); start = time.perf_counter()
        logits, cache, _ = model(x)
        synchronize(device); prefill = time.perf_counter() - start
        before_bytes = cache_bytes(cache)
        next_token = logits[:, -1].argmax(-1, keepdim=True)
        del logits
        generated = []
        synchronize(device); start = time.perf_counter()
        for _ in range(config["decode_tokens"]):
            logits, cache, _ = model(next_token, cache)
            next_token = logits[:, -1].argmax(-1, keepdim=True)
            generated.append(next_token)
        synchronize(device); decoding = time.perf_counter() - start
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite decoding logits")
        if repetition:
            results.append({"repetition": repetition, "prefill_seconds": prefill,
                            "prefill_tokens_per_second": x.numel() / prefill,
                            "decode_seconds": decoding, "decode_tokens_per_second": config["decode_tokens"] / decoding,
                            "cache_bytes_after_prefill": before_bytes, "cache_bytes_after_decode": cache_bytes(cache),
                            "memory_before": baseline, "memory": memory(device),
                            "generated_ids": torch.cat(generated, -1).cpu().tolist()})
        del cache, logits, generated
    return {"length": ex["length"], "batch": 1, "warmup_repetitions": 1,
            "sdpa_dispatch": "PyTorch automatic; selected kernel not profiled", "repetitions": results}


def provenance(config, device):
    files = sorted((ROOT / "src/genesis").glob("*.py")) + sorted((ROOT / "experiments/EXP-001").glob("*.py"))
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True)
    matches = all(subprocess.run(["git", "show", f"HEAD:{p.relative_to(ROOT)}"], cwd=ROOT, capture_output=True).stdout == p.read_bytes() for p in files)
    if config.get("require_source_freeze", False) and not matches:
        raise ValueError("Commit evaluated sources before this run")
    data = {"git_commit": commit, "tracked_dirty": bool(status), "sources_match_git_commit": matches,
            "config_sha256_canonical": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
            "config": config, "python": platform.python_version(),
            "pytorch": str(torch.__version__), "cuda_runtime": torch.version.cuda, "device": str(device),
            "cpu": platform.processor(), "threads": torch.get_num_threads(),
            "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "tf32": torch.backends.cuda.matmul.allow_tf32,
            "scope": "Single-seed pipeline pilot; no architecture superiority or seed variance inference"}
    evidence = ROOT / "experiments/EXP-001/PREFLIGHT.json"
    data["preflight"] = json.loads(evidence.read_text()) if evidence.exists() else "UNRECORDED_SMOKE_ONLY"
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        data.update(gpu=props.name, vram_bytes=props.total_memory, free_total_vram=list(torch.cuda.mem_get_info(device)))
        data["driver"] = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()
    return data


def run(config, out, device, calibration=False):
    out.mkdir(parents=True, exist_ok=False)
    outer = time.perf_counter()
    deadline = outer + config["wall_budget_seconds"]
    torch.set_num_threads(config.get("cpu_threads", 2))
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    dump(out / "metadata.json", provenance(config, device))
    configs, counts = model_cfgs(config)
    dump(out / "model_configs.json", {"configs": configs, "parameters": counts})
    corpus = build_corpus(config, include_test=False)
    dump(out / "development_data.json", corpus)
    records = {}
    for family in config["families"]:
        record = {"status": "STARTED", "parameters": counts[family], "seed": config["seed"]}
        records[family] = record
        dump(out / "progress.json", records)
        model, optimizer, history = None, None, []
        family_start = time.perf_counter()
        try:
            if time.perf_counter() >= deadline:
                raise TimeoutError("Campaign budget exhausted before this model")
            torch.manual_seed(config["seed"])
            if device.type == "cuda":
                torch.cuda.empty_cache()
            start = time.perf_counter()
            model = MemoryLM(ModelConfig(**configs[family])).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
            synchronize(device)
            record["setup_seconds"] = time.perf_counter() - start
            reset_peak(device); record["train_memory_before"] = memory(device)
            synchronize(device); start = time.perf_counter()
            model.train()
            for step in range(config["steps"]):
                if time.perf_counter() >= deadline:
                    raise TimeoutError("Training budget exhausted")
                batch = corpus["train"][step * config["batch_size"]:(step + 1) * config["batch_size"]]
                x, labels = tensors(batch, device)
                optimizer.zero_grad(set_to_none=True)
                logits, cache, stats = model(x)
                loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip_grad_norm"], error_if_nonfinite=True)
                item = {"step": step + 1, "loss": float(loss.detach().cpu()), "gradient_norm_before_clip": float(norm.cpu()),
                        "query_accuracy": float((logits.argmax(-1)[labels != -100] == labels[labels != -100]).float().mean().detach().cpu()),
                        "hybrid": {k: float(v.cpu()) for k, v in stats.items()}}
                if family == "hybrid" and (step == 0 or (step + 1) % config["validation_every"] == 0):
                    for name in ("attention", "memory", "fuse"):
                        grads = [p.grad.detach().square().sum() for b in model.blocks for p in getattr(b.mixer, name).parameters() if p.grad is not None]
                        item[f"{name}_gradient_norm"] = float(torch.stack(grads).sum().sqrt().cpu())
                optimizer.step()
                history.append(item)
                record["completed_steps"] = step + 1
                if device.type == "cuda" and torch.cuda.max_memory_allocated(device) > config.get("allocation_limit_bytes", 5 * 1024**3):
                    raise MemoryError("Configured allocation limit exceeded")
                del logits, cache, loss, stats
                if (step + 1) % config["validation_every"] == 0 or step + 1 == config["steps"]:
                    synchronize(device)
                    elapsed = time.perf_counter() - start
                    train_peak = memory(device)
                    rows, validation = predict(model, corpus["validation"], device, deadline)
                    history[-1]["validation"] = {**validation, "accuracy": summarize(rows, config["task"])["groups"]["all"]["accuracy"]}
                    # Preserve peaks across eval's reset and exclude validation from training-only time.
                    record.setdefault("train_segments", []).append({"seconds": elapsed, "memory": train_peak})
                    dump(out / f"{family}_history.json", history)
                    model.train(); reset_peak(device); synchronize(device); start = time.perf_counter()
            synchronize(device)
            record["train_seconds_excluding_validation"] = sum(s["seconds"] for s in record["train_segments"])
            record["train_tokens"] = config["steps"] * config["batch_size"] * config["train_length"]
            record["supervised_queries"] = config["steps"] * config["batch_size"] * config["task"]["queries"]
            record["train_tokens_per_second"] = record["train_tokens"] / record["train_seconds_excluding_validation"]
            ckpt = out / f"{family}.pt"
            torch.save({"model": model.state_dict(), "config": configs[family], "seed": config["seed"], "steps": config["steps"]}, ckpt)
            record["checkpoint_sha256"] = hashlib.sha256(ckpt.read_bytes()).hexdigest()
            record["training_phase_wall_seconds"] = time.perf_counter() - family_start
            record["status"] = "TRAINED"
            if calibration:
                record["eval_cost_probes"] = []
                for length in config.get("probe_lengths", [config["train_length"]]):
                    probe = sample(MQARConfig(**config["task"]), length, 8, "delay", config["data_seed"], "smoke", 0)
                    _, measurement = predict(model, [probe], device, deadline)
                    record["eval_cost_probes"].append({"length": length, "seconds": measurement["seconds"], "memory": measurement["memory"]})
                record["status"] = "CALIBRATION_COMPLETE"
        except Exception as exc:
            record["status"], record["error"], record["traceback"] = "FAILED", str(exc), traceback.format_exc()
            dump(out / f"{family}_partial_history.json", history)
        finally:
            del model, optimizer
            gc.collect()
        dump(out / "progress.json", records)
    # Open pilot test ONLY after all final checkpoints have been frozen.
    if not calibration and all(r["status"] == "TRAINED" for r in records.values()):
        corpus = build_corpus(config, include_test=True)
        dump(out / "corpus.json", corpus)
        for family in config["families"]:
            record = records[family]
            phase_start = time.perf_counter()
            try:
                model = MemoryLM(ModelConfig(**configs[family])).to(device)
                model.load_state_dict(torch.load(out / f"{family}.pt", map_location=device, weights_only=True)["model"])
                rows, evaluation = predict(model, corpus["test"], device, deadline)
                dump(out / f"{family}_predictions.json", rows)
                record["evaluation"], record["metrics"] = evaluation, summarize(rows, config["task"])
                record["performance"] = []
                for length in config["perf_lengths"]:
                    ex = next(e for e in corpus["test"] if e["length"] == length and e["associations"] == 8 and e["task"] == "delay")
                    record["performance"].append(performance(model, ex, device, config, deadline))
                if family == "hybrid":
                    record["lesions"] = {}
                    subset = [e for e in corpus["test"] if e["length"] in config["lesion_lengths"] and e["associations"] == 8]
                    for mode in ("attention_only", "memory_only", "fixed_half", "no_delta_rule"):
                        lesion_rows, timing = predict(model, subset, device, deadline, mode)
                        dump(out / f"hybrid_lesion_{mode}.json", lesion_rows)
                        record["lesions"][mode] = {"metrics": summarize(lesion_rows, config["task"]), "evaluation": timing}
                record["status"] = "COMPLETE"
                record["evaluation_phase_wall_seconds"] = time.perf_counter() - phase_start
                del model
                gc.collect()
            except Exception as exc:
                record["status"], record["error"], record["traceback"] = "EVAL_FAILED", str(exc), traceback.format_exc()
            dump(out / "progress.json", records)
    result = {"records": records, "wall_seconds": time.perf_counter() - outer, "budget_seconds": config["wall_budget_seconds"],
              "training_seed_variance": "NOT_MEASURED_SINGLE_SEED", "calibration": calibration,
              "all_complete": all(r["status"] == ("CALIBRATION_COMPLETE" if calibration else "COMPLETE") for r in records.values())}
    dump(out / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--calibration", action="store_true")
    args = parser.parse_args()
    result = run(json.loads(Path(args.config).read_text()), Path(args.out), torch.device(args.device), args.calibration)
    print(json.dumps({"all_complete": result["all_complete"], "wall_seconds": result["wall_seconds"]}))
    if not result["all_complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
