"""Arithmetic invariants only. No optimizers, forward pass, GPU or downloaded code."""
import math

from tools.foundation_costs import Design, designs, estimate, official_counts


def test_parameter_shapes_and_budget_contract():
    for a, b, c in zip(designs()[::3], designs()[1::3], designs()[2::3]):
        for x in (a,b,c):
            assert sum(math.prod(s) for s in x.shapes()) == x.count()["total"]
            assert sum(math.prod(s) for s in x.shapes(True)) == x.count()["active_conventional"]
        assert abs(b.count()["total"]/a.count()["total"]-1) < .05
        assert c.count()["active_conventional"]-b.count()["total"] == c.count()["router_total"]
        assert c.count()["total"] > c.count()["active_conventional"]


def test_cache_grows_and_recurrent_state_does_not():
    for x in designs():
        short,long = estimate(x,4096),estimate(x,32768)
        assert long["BF16_KV_GiB"] == 8*short["BF16_KV_GiB"]
        assert long["FP32_recurrent_state_GiB"] == short["FP32_recurrent_state_GiB"]
        assert long["training_flops_per_token"] > short["training_flops_per_token"]
    a,b,c = designs()[:3]
    assert estimate(a,4096)["BF16_KV_GiB"] == 4*estimate(b,4096)["BF16_KV_GiB"]


def test_dense_ffn_equals_selected_expert_ffn():
    b,c = designs()[1:3]
    assert b.ffn % 192 == 0
    assert 3*b.d*b.ffn == (c.topk+1)*3*c.d*(c.ffn//3)
    # Single layer main projection contract independently hand-derived at d512.
    a = Design("A","test",512,4,1536)
    assert a.count()["attention_per_layer"] == 655488


def test_official_snapshot_identity():
    result = official_counts()
    for name in ("olmo","kimi_linear","deepseek"):
        assert result[name]["constructor_total"] == result[name]["HF_total"]
    nemo = result["nemotron"]
    assert nemo["main_constructor_independent_review"]+nemo["MTP_review"] == nemo["HF_total"]
    qwen = result["qwen38"]
    assert sum(qwen[k] for k in ("text_main_independent_review","ngram_independent_review",
                                "vision_independent_review","unreconciled_MTP_export_remainder")) == qwen["HF_BF16_total"]
