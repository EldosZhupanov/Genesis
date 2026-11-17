"""CPU-only analytical design calculator; no model execution or training.

Shapes describe our proposed A/B/C, not imported implementations of vendor models.
One multiply-add is two FLOPs. Activation numbers are planning proxies, not bounds.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import time

GIB = 2**30
SCALES = {"S": (512, 12), "M": (1024, 24), "L": (2048, 28), "XL": (4096, 32)}


@dataclass(frozen=True)
class Design:
    family: str
    scale: str
    d: int
    layers: int
    ffn: int
    vocab: int = 32768
    head: int = 64
    conv: int = 4
    experts: int = 8
    topk: int = 2

    @property
    def heads(self):
        return self.d // self.head

    @property
    def kv_heads(self):
        return self.heads // 4

    @property
    def recurrent_layers(self):
        return 0 if self.family == "A" else self.layers * 3 // 4

    @property
    def attention_layers(self):
        return self.layers - self.recurrent_layers

    def shapes(self, active=False):
        """Independent enumeration of actual learned tensor shapes; no allocation."""
        d, h, H, m, V = self.d, self.head, self.heads, self.ffn, self.vocab
        shapes = [(V, d), (V, d), (d,)]  # untied embedding, LM head, final norm
        for i in range(self.layers):
            shapes += [(d,), (d,)]
            recurrent = self.family != "A" and i % 4 != 3
            if recurrent:
                # Q,K,V,output gate,output projection; alpha,beta; conv; two biases; norm
                shapes += [(d, d)] * 5 + [(H, d)] * 2
                shapes += [(d, self.conv)] * 3 + [(H,), (H,), (h,)]
            else:
                shapes += [(d, d), (self.kv_heads * h, d),
                           (self.kv_heads * h, d), (d, d), (h,), (h,)]
            if self.family == "C" and i > 0:
                shapes += [(self.experts, d)]
                n = (self.topk if active else self.experts) + 1  # plus shared expert
                shapes += [(m // 3, d), (m // 3, d), (d, m // 3)] * n
            else:
                shapes += [(m, d), (m, d), (d, m)]
        return shapes

    def count(self):
        d, H, h = self.d, self.heads, self.head
        att = 2 * d*d + 2 * d*self.kv_heads*h + 2*h
        gdn = 5*d*d + 2*d*H + 3*d*self.conv + 2*H + h
        common = 2*self.vocab*d + (2*self.layers+1)*d
        common += self.attention_layers*att + self.recurrent_layers*gdn
        ffn_dense = 3*d*self.ffn
        total_ffn = active_ffn = self.layers*ffn_dense
        routers = 0
        if self.family == "C":
            routers = (self.layers-1)*self.experts*d
            total_ffn = ffn_dense + (self.layers-1)*(self.experts+1)*d*self.ffn
            active_ffn = self.layers*ffn_dense
        total = common + total_ffn + routers
        active = common + active_ffn + routers
        # Input table lookup is not a V*d GEMM. Norms and scalar parameters also excluded.
        scalar = (2*self.layers+1)*d + self.attention_layers*2*h
        scalar += self.recurrent_layers*(2*H+h)
        linear = active - self.vocab*d - scalar - self.recurrent_layers*3*d*self.conv
        return {"total": total, "active_conventional": active,
                "linear_active": linear, "attention_per_layer": att,
                "gdn_per_layer": gdn, "router_total": routers}


def designs():
    out = []
    for scale, (d, L) in SCALES.items():
        a = Design("A", scale, d, L, 3*d)
        target = a.count()["total"]
        # Search only FFN width, fixed d/L/mixer recipe; 192 makes expert width divisible64.
        m = min(range(192, 4*d+1, 192),
                key=lambda m: (abs(Design("B", scale, d, L, m).count()["total"]-target), m))
        out += [a, Design("B", scale, d, L, m), Design("C", scale, d, L, m)]
    return out


def mla_variant(x):
    """Optional A-MLA design, not a claim about any released checkpoint."""
    d, H = x.d, x.heads
    rq, rkv, nope, rope, value = d//4, d//8, 64, 32, 64
    weights = d*rq + rq*H*(nope+rope) + d*(rkv+rope)
    weights += rkv*H*(nope+value) + H*value*d + rq+rkv
    n = 2*x.vocab*d + (2*x.layers+1)*d + x.layers*(weights+3*d*x.ffn)
    return {"r_q": rq, "r_kv": rkv, "d_rope": rope, "params": n,
            "BF16_compressed_cache_bytes_per_token": 2*x.layers*(rkv+rope),
            "absorbed_attention_decode_flops_per_prefix_token":
                2*x.layers*H*(2*rkv+rope),
            "status": "optional formula only; compressed cache requires compatible absorbed kernel"}


def estimate(x, T, batch=1):
    n = x.count()
    d, H, h, L, R = x.d, x.heads, x.head, x.attention_layers, x.recurrent_layers
    linear_forward = 2*batch*T*n["linear_active"]
    att_forward = 2*batch*L*H*h*T*(T+1)  # useful causal triangle, two GEMMs
    recurrence_forward = batch*T*R*(7*H*h*h+6*x.conv*d)
    train_flops = 3*(linear_forward+att_forward+recurrence_forward)
    cache = 2*batch*T*L*x.kv_heads*h*2
    recurrent_state = 4*batch*R*H*h*h
    conv_state = 2*batch*R*3*d*x.conv
    checkpoint_boundaries = 2*batch*T*(x.layers+1)*d
    working = 2*batch*T*(12*d+3*x.ffn)
    chunk_state = 4*batch*math.ceil(T/64)*H*h*h if R else 0
    dispatch = 4*batch*T*x.topk*d if x.family == "C" else 0
    logits_loss = 6*batch*T*x.vocab
    activation_proxy = checkpoint_boundaries+working+chunk_state+dispatch+logits_loss
    adam = 16*n["total"]
    decode = 2*n["linear_active"] + 4*L*H*h*(T+1) + R*(7*H*h*h+6*x.conv*d)
    return {"sequence_length": T, "batch": batch,
            "training_flops_reference_arithmetic": train_flops,
            "training_flops_per_token": train_flops/(batch*T),
            "prefill_flops_reference_arithmetic": linear_forward+att_forward+recurrence_forward,
            "decode_flops_one_token_at_prefix_T_batch1": decode,
            "BF16_weights_GiB": 2*n["total"]/GIB,
            "int4_weights_floor_GiB": 0.5*n["total"]/GIB,
            "mixed_AdamW_state_GiB": adam/GIB,
            "BF16_KV_GiB": cache/GIB,
            "FP32_recurrent_state_GiB": recurrent_state/GIB,
            "BF16_conv_state_GiB": conv_state/GIB,
            "activation_planning_proxy_GiB": activation_proxy/GIB,
            "planning_GPU_GiB_including_20pct_free": (adam+activation_proxy)/0.8/GIB,
            "training_FLOPs_for_token_budgets":
                {str(D): D*train_flops/(batch*T) for D in (10**10, 10**11, 10**12)},
            "C_forward_wire_payload_bytes_per_moe_layer_remote_fraction_1":
                2*batch*T*x.topk*d*2 if x.family == "C" else 0,
            "C_distinct_routed_experts_batch16_uniform_approx":
                x.experts*(1-(1-x.topk/x.experts)**16) if x.family == "C" else 0}


def official_counts():
    """Constructor-derived integers, cross-checked independently against HF metadata.

    These formulas count source tensor shapes; no author code is imported/executed.
    """
    d, V, L, K, Z, H = 3840, 100352, 32, 2880, 5760, 30
    olmo = 2*V*d + L*3*d*11008 + 8*(4*d*d+2*d)
    olmo += 24*(d*(2*K+3*Z+2*H)+(2*K+Z)*4+2*H+192)+(2*L+1)*d
    d,V,H,Z = 2304,163840,32,4096
    kda = 4*d*Z+3*Z*4+H+2*(d*128+128*Z)+Z+d*H+128
    mla = d*H*192+d*576+512+512*H*256+H*128*d
    moe = 3*d*1024*257+256*d+256
    kimi = 2*V*d+3*d*9216+26*moe+20*kda+7*mla+55*d
    kimi_active = kimi-26*248*3*d*1024
    d,V,H = 7168,129280,128
    mla_ds = d*1536+1536*H*192+1536+d*576+512+512*H*256+H*128*d
    dense = 3*d*18432
    moe_ds = 3*d*2048*257+256*d+256
    ds = 2*V*d+61*mla_ds+3*dense+58*moe_ds+123*d
    ds_mtp = mla_ds+moe_ds+5*d+2*d*d
    ds_checkpoint = ds+ds_mtp+2*V*d
    return {"olmo": {"constructor_total": olmo, "HF_total": 7430870688,
                     "minus_one_Vd": olmo-100352*3840,
                     "minus_two_Vd": olmo-2*100352*3840},
            "kimi_linear": {"constructor_total": kimi, "HF_total": 49122681728,
                            "active_including_both_embeddings": kimi_active,
                            "active_excluding_input": kimi_active-163840*2304,
                            "active_excluding_both_embeddings": kimi_active-2*163840*2304},
            "deepseek": {"main_total": ds, "MTP_new": ds_mtp,
                         "export_duplicate_embeddings": 2*V*d,
                         "constructor_total": ds_checkpoint, "HF_total": 684489845504,
                         "active_main_including_both_embeddings": ds-58*248*3*d*2048},
            "nemotron": {"main_constructor_independent_review": 120668687360,
                         "MTP_review": 2942324736, "HF_total": 123611012096},
            "qwen38": {"text_main_independent_review": 125743653760,
                       "ngram_independent_review": 51200245760,
                       "vision_independent_review": 448931056,
                       "HF_BF16_total": 179999981424,
                       "unreconciled_MTP_export_remainder": 2607150848,
                       "status": "partial reconciliation only; no exact MTP split established"}}


def run(output):
    import torch  # local installed library only; meta tensors never allocate weights
    root = Path(__file__).resolve().parents[1]
    started = time.perf_counter()
    rows = []
    for x in designs():
        counts = x.count()
        meta = torch.nn.ParameterList([
            torch.nn.Parameter(torch.empty(shape, device="meta")) for shape in x.shapes()
        ])
        meta_count = sum(p.numel() for p in meta)
        assert meta_count == counts["total"]
        assert sum(math.prod(s) for s in x.shapes(True)) == counts["active_conventional"]
        rows.append({"design": asdict(x), "counts": counts, "meta_count": meta_count,
                     "costs": [estimate(x, T) for T in (4096, 32768)],
                     "optional_MLA": mla_variant(x) if x.family == "A" else None})
    for item in official_counts().values():
        if "constructor_total" in item:
            assert item["constructor_total"] == item["HF_total"]
    output.mkdir(parents=True, exist_ok=False)
    metadata = {"base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root).decode().strip(),
                "branch": subprocess.check_output(["git", "branch", "--show-current"], cwd=root).decode().strip(),
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "torch": torch.__version__, "python": platform.python_version(),
                "system": platform.platform(), "seed": None,
                "execution": "integer arithmetic and CPU meta shapes only; no weights/training/GPU kernels",
                "elapsed_seconds": time.perf_counter()-started}
    for name, data in (("estimates.json", rows), ("official_counts.json", official_counts()),
                       ("metadata.json", metadata)):
        (output/name).write_text(json.dumps(data, indent=2, sort_keys=True)+"\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
