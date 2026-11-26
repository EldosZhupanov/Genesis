"""Prospective model integration; historical foundation implementations are intact.

Same parameters/equations as foundation.py. Explicit operator injection permits
CPU full-worker tests without importing FLA, Triton or touching CUDA. Optimized
execution is NEVER replaced by a CPU/Python scan without a CPU_MOCK label.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict
import torch
from torch.nn import functional as F
from .foundation import FoundationLM, FoundationConfig, GDN, GQA, _rotate
from .foundation_gdn import scan, triangular_chunk


def tensor_description(x):
    if x is None:
        return None
    return dict(shape=list(x.shape), stride=list(x.stride()), dtype=str(x.dtype),
                contiguous=x.is_contiguous())


class Operator004:
    """FLA call contract, supplied audited functions by an owned future worker."""
    def __init__(self, chunk, recurrent, *, cpu_mock=False, trace=None):
        self.functions = dict(fla_chunk=chunk, fla_recurrent=recurrent)
        self.cpu_mock = cpu_mock
        self.trace = trace if trace is not None else []

    def __call__(self, q, k, v, g, beta, state, mode):
        if mode not in self.functions:
            raise ValueError('Explicit FLA mode required')
        if not q.is_cuda and not self.cpu_mock:
            raise ValueError('No optimized CPU fallback')
        if mode == 'fla_recurrent' and torch.is_grad_enabled():
            raise ValueError('Recurrent backend is inference-only')
        if q.dtype != k.dtype or q.dtype != v.dtype:
            raise ValueError('qkv dtype mismatch')
        if q.dtype not in (torch.bfloat16, torch.float32) or any(
                x.dtype != torch.float32 for x in (g, beta)):
            raise ValueError('Mixed-precision gate contract')
        if state is not None and state.dtype != torch.float32:
            raise ValueError('FP32 state required')
        b, t, h, key = q.shape
        if k.shape != q.shape or v.shape[:3] != (b, t, h) or g.shape != (b, t, h) or beta.shape != g.shape:
            raise ValueError('Operator shape contract')
        if state is not None and state.shape != (b, h, key, v.shape[-1]):
            raise ValueError('State layout contract')
        if any(not torch.isfinite(x).all() for x in (q,k,v,g,beta) if x is not None):
            raise ValueError('Nonfinite operator input')
        if bool((g>0).any()) or bool(((beta<0)|(beta>2)).any()):
            raise ValueError('Decay/beta domain violation')
        xs = [x.contiguous() if x is not None else None for x in (q, k, v, g, beta, state)]
        self.trace.append(dict(scope='CPU_MOCK' if self.cpu_mock else 'GPU', mode=mode,
                               before=[tensor_description(x) for x in (q, k, v, g, beta, state)],
                               after=[tensor_description(x) for x in xs],
                               log_alpha_min=float(g.detach().min()),log_alpha_max=float(g.detach().max()),
                               beta_min=float(beta.detach().min()),beta_max=float(beta.detach().max())))
        kw = dict(zip(('q', 'k', 'v', 'g', 'beta', 'initial_state'), xs))
        kw.update(scale=1., output_final_state=True, state_v_first=False,
                  use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=False,
                  allow_neg_eigval=False)
        if mode == 'fla_chunk':
            kw['chunk_size'] = 64
        out, final = self.functions[mode](**kw)
        if out.shape != v.shape or out.dtype != v.dtype or final.shape != (b, h, key, v.shape[-1]) or final.dtype != torch.float32:
            raise ValueError('Output dtype/shape contract')
        if not torch.isfinite(out).all() or not torch.isfinite(final).all():
            raise ValueError('Nonfinite operator output')
        return out, final


class IntegratedGDN(GDN):
    """Same projections, convolution, normalization and update as frozen GDN."""
    operator = None

    def forward(self, x, rope=None, valid=None, cache=None, reset=None, backend='reference'):
        b, t, d = x.shape
        c = self.c
        h = d // c.head
        history = x.new_zeros(b, 3*d, c.conv-1) if cache is None else cache['conv']
        matrix = None if cache is None else cache['matrix']
        if reset is not None:
            history = history * ~reset[:, None, None]
            if matrix is not None:
                matrix = matrix * ~reset[:, None, None, None]
        raw = torch.cat((self.q(x), self.k(x), self.v(x)), dim=-1).transpose(1, 2)
        if valid is not None:
            raw = raw * valid[:, None, :]
        combined = torch.cat((history, raw), dim=-1)
        mixed = F.silu(F.conv1d(combined, self.conv_weight, groups=3*d)).transpose(1, 2)
        q, k, v = [a.view(b, t, h, c.head) for a in mixed.chunk(3, dim=-1)]
        q, k = [F.normalize(a if a.dtype == torch.float64 else a.float(),
                             dim=-1, eps=c.key_eps).to(a.dtype) for a in (q, k)]
        # a/b projections follow model dtype; nonlinear gate arithmetic is FP32.
        log_alpha = -self.A_log.float().exp() * F.softplus(self.a(x).float()+self.dt_bias.float())
        beta = 2*torch.sigmoid(self.b(x).float())
        if valid is not None:
            log_alpha = log_alpha * valid[..., None]
            beta = beta * valid[..., None]
        if backend in ('fla_chunk', 'fla_recurrent'):
            if self.operator is None:
                raise RuntimeError('Audited operator injection required; no silent fallback')
            out, final = self.operator(q, k, v, log_alpha, beta, matrix, backend)
        else:
            if backend not in ('reference', 'oracle_chunk'):
                raise ValueError('Unknown backend')
            fn = scan if backend == 'reference' else triangular_chunk
            out, final = fn(q, k, v, log_alpha, beta, matrix)
            out = out.to(v.dtype)
        gate = self.gate(x).view(b, t, h, c.head)
        y = self.out((self.outnorm(out.to(x.dtype))*F.silu(gate)).reshape(b, t, d))
        if valid is not None:
            y = y * valid[..., None]
            n = valid.sum(1)
            indices = n[:, None, None]+torch.arange(c.conv-1, device=x.device)[None, None, :]
            history = combined.gather(-1, indices.expand(b, 3*d, c.conv-1))
        else:
            history = combined[:, :, -(c.conv-1):].clone()
        return y, dict(matrix=final, conv=history)


class ExplicitGQA(GQA):
    """Independent attention oracle: explicit QK, causal masking, softmax, AV.

    Shared projection/norm/RoPE policy; attention algorithm independent of SDPA.
    Not a full FP64 oracle: inherited model gate/RoPE policy remains explicit.
    """
    def forward(self, x, rope, valid=None, cache=None, reset=None, **_):
        b, t, d = x.shape
        c = self.c
        h = d // c.head
        q = self.qnorm(self.q(x).view(b, t, h, c.head)).transpose(1, 2)
        k = self.knorm(self.k(x).view(b, t, c.kv_heads, c.head)).transpose(1, 2)
        v = self.v(x).view(b, t, c.kv_heads, c.head).transpose(1, 2)
        q, k = [_rotate(a, *rope) for a in (q, k)]
        old = 0
        key_valid = valid
        if cache is not None:
            old = cache['k'].shape[2]
            old_valid = cache['valid']
            if old_valid is None:
                old_valid = torch.ones(b, old, dtype=torch.bool, device=x.device)
            if reset is not None:
                old_valid = old_valid & ~reset[:, None]
            new_valid = valid if valid is not None else torch.ones(b, t, dtype=torch.bool, device=x.device)
            key_valid = torch.cat((old_valid, new_valid), 1)
            k, v = [torch.cat((cache[name], a), 2) for name, a in (('k', k), ('v', v))]
        mask = torch.arange(old+t, device=x.device)[None, :] <= old+torch.arange(t, device=x.device)[:, None]
        mask = mask[None, None]
        if key_valid is not None:
            mask = mask & key_valid[:, None, None, :]
        if valid is not None:
            mask = mask & valid[:, None, :, None]
        ke, ve = [a.repeat_interleave(h//c.kv_heads, dim=1) for a in (k, v)]
        logits = (q.double() @ ke.double().transpose(-1, -2)) / math.sqrt(c.head)
        logits = logits.masked_fill(~mask, -torch.inf)
        # All-masked padded rows are exactly zero, not NaN softmax rows.
        has_key = mask.any(-1, keepdim=True)
        probs = torch.where(has_key, logits, torch.zeros_like(logits)).softmax(-1)
        probs = probs * has_key
        y = self.out((probs @ ve.double()).to(x.dtype).transpose(1, 2).reshape(b, t, d))
        if valid is not None:
            y = y * valid[..., None]
        return y, dict(k=k, v=v, valid=key_valid)


class Model004(FoundationLM):
    def __init__(self, config, *, operator=None, independent_attention=False):
        super().__init__(config)
        # Preserve original constructor's exact weights and RNG consumption.
        with torch.random.fork_rng(devices=[]):
            for block in self.blocks:
                old = block.mixer
                cls = IntegratedGDN if isinstance(old, GDN) else ExplicitGQA if independent_attention else None
                if cls is not None:
                    new = cls(config)
                    new.load_state_dict(old.state_dict())
                    if isinstance(new, IntegratedGDN):
                        new.operator = operator
                    block.mixer = new

    def forward(self, ids, state=None, lengths=None, reset=None, backend='reference', last_only=False):
        if last_only and lengths is not None and bool((lengths != ids.shape[1]).any()):
            raise ValueError('last_only selects physical final token; right-padded rows require full logits')
        if reset is not None and reset.shape != (ids.shape[0],):
            raise ValueError('Reset must have one boolean per row')
        return super().forward(ids, state, lengths, reset, backend, last_only)


def weight_hash(model):
    digest = hashlib.sha256()
    for name, x in model.state_dict().items():
        a = x.detach().cpu().contiguous()
        digest.update((name+str(a.dtype)+str(tuple(a.shape))).encode())
        digest.update(a.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def storage_accounting(state):
    """Unique physical storages, logical payload and aliases reported separately."""
    groups = {}
    tensors = [('positions', state.positions)] + [
        (str(i)+'/'+name, x) for i, layer in enumerate(state.layers) if layer
        for name, x in layer.items() if isinstance(x, torch.Tensor)]
    for name, x in tensors:
        key = (str(x.device), x.untyped_storage().data_ptr())
        row = groups.setdefault(key, dict(storage_bytes=x.untyped_storage().nbytes(), tensors=[]))
        row['tensors'].append(dict(name=name, logical_bytes=x.numel()*x.element_size(), **tensor_description(x)))
    return dict(logical_by_kind=state.bytes_by_kind(), unique_storage_bytes=sum(x['storage_bytes'] for x in groups.values()),
                storages=list(groups.values()))


def configuration_record(family):
    c = FoundationConfig.scale_s(family)
    with torch.device('meta'):
        m = FoundationLM(c)
    count = sum(p.numel() for p in m.parameters())
    assert count == {'A': 69744640, 'B': 68693584}[family]
    return dict(config=asdict(c), parameters=count, query_heads=c.d//c.head,
                gdn_heads=c.d//c.head if family == 'B' else 0,
                attention_layers=12 if family == 'A' else 3, gdn_layers=0 if family == 'A' else 9,
                tying=False, projection_bias=False)
