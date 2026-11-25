# Static official dtype contract

Primary authority is the reviewed fla-core0.6.0 wheel/extracted source, not a new
unreviewed download. Wheel SHA256
b0708b70e0b119cd58a0a5146ea56cb175cef6ed969d8ac60267e3e077ce3ebd,
revision413ad2c655ece57b94bc9ddc51fdbd43cf09d984. Dependency audit rechecks every
wheel/RECORD entry. Official repository:
https://github.com/fla-org/flash-linear-attention/tree/413ad2c655ece57b94bc9ddc51fdbd43cf09d984
Browser retrieval was unavailable; local verified official source is used.

Paths relative to extracted fla-core/fla/ops:

- gated_delta_rule/fused_recurrent.py:208-215 output empty_like(v), state explicitFP32;
  kernel104-112 FP32stateaccumulation,162/181 stores cast to output/state dtype.
- gated_delta_rule/chunk.py:335 output to(q.dtype);392-394 gradients dq/dk/dv
  cast to input q/k/v, dg/db to gate dtype;dh0 returned.
- common/chunk_delta_h.py:716-723 finalstate explicitFP32,788/795 dh0 explicitFP32.
- gated_delta_rule/chunk.py:536-540 chunk_size supports16/32/64; here64.
- gated_delta_rule/chunk.py:286-288 optional beta sigmoid only when enabled;
  externally supplied beta>1 unchanged when disabled. No range clamp added.
- gated_delta_rule/fused_recurrent.py backward is not a training path; use chunk.

Chosen contract: BF16 q/k/v, FP32 logalpha,beta,h0; BF16 output, FP32 state;
BF16 q/k/v gradients, FP32 gate/state gradients. There is no claim that every
alternative gate dtype is rejected by official Python validation. We avoid casting
all tensors through autocast and explicitly check actual dtype at runtime.
No FLA/Triton imports or JIT are needed for this static review.
