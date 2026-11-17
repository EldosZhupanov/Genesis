"""GDN mathematical oracles and an explicit adapter to vetted FLA kernels.

Canonical state layout is key-by-value [B,H,K,V]. No third-party import at module
import time. Reference functions are correctness tools, never performance baselines.
"""
from __future__ import annotations

import torch


def scan(q, k, v, log_alpha, beta, initial_state=None):
    """Independent direct recurrence, preserving double for finite differences."""
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    q,k,v,log_alpha,beta = [x.to(dtype) for x in (q,k,v,log_alpha,beta)]
    B,T,H,K = q.shape
    state = (q.new_zeros(B,H,K,v.shape[-1]) if initial_state is None
             else initial_state.to(dtype))
    outputs = []
    for t in range(T):
        state = state * log_alpha[:,t].exp()[...,None,None]
        predicted = torch.einsum('bhk,bhkv->bhv',k[:,t],state)
        correction = beta[:,t,:,None] * (v[:,t]-predicted)
        state = state + k[:,t,...,None] * correction[:,:,None,:]
        outputs.append(torch.einsum('bhk,bhkv->bhv',q[:,t],state))
    return torch.stack(outputs,dim=1).to(v.dtype),state


def triangular_chunk(q, k, v, log_alpha, beta, initial_state=None, chunk_size=16):
    """Independent block oracle: solve triangular system of write residuals.

    This is a PyTorch oracle, not the official parallel GPU kernel. Only small
    chunks are used so exponent ratios do not span an arbitrarily long history.
    """
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    q,k,v,g,beta = [x.to(dtype) for x in (q,k,v,log_alpha,beta)]
    B,T,H,K = q.shape
    state = q.new_zeros(B,H,K,v.shape[-1]) if initial_state is None else initial_state.to(dtype)
    outputs = []
    for start in range(0,T,chunk_size):
        qc,kc,vc,gc,bc = [x[:,start:start+chunk_size].transpose(1,2)
                          for x in (q,k,v,g,beta)]
        C = qc.shape[2]
        a = gc.cumsum(-1).exp()
        ratio = a[...,None]/a[...,None,:]
        inner = kc @ kc.transpose(-1,-2)
        lower = (bc[...,None]*ratio*inner).tril(-1)
        lower = lower + torch.eye(C,device=q.device,dtype=dtype)
        rhs = bc[...,None]*(vc-a[...,None]*(kc@state))
        updates = torch.linalg.solve_triangular(lower,rhs,upper=False,unitriangular=True)
        read = a[...,None]*(qc@state)
        read = read + ((ratio*(qc@kc.transpose(-1,-2))).tril() @ updates)
        state = a[...,-1,None,None]*state + kc.transpose(-1,-2) @ (
            (a[...,-1,None]/a)[...,None]*updates)
        outputs.append(read.transpose(1,2))
    return torch.cat(outputs,dim=1),state


def execute(q,k,v,g,beta,state=None,mode='reference',output_state=True):
    if mode == 'reference':
        o,s = scan(q,k,v,g,beta,state)
        return o.to(v.dtype),s if output_state else None
    if mode == 'oracle_chunk':
        return triangular_chunk(q,k,v,g,beta,state)
    if mode not in ('fla_chunk','fla_recurrent'):
        raise ValueError(f'Unknown GDN backend {mode}')
    if not q.is_cuda:
        raise ValueError('FLA backend requires a qualified GPU; no silent fallback')
    if mode == 'fla_recurrent' and torch.is_grad_enabled():
        raise ValueError('Fused recurrent path is inference-only; use chunk for gradients')
    # Delayed import: dependency audit and watchdog must precede this call.
    from fla.ops.gated_delta_rule import (
        chunk_gated_delta_rule, fused_recurrent_gated_delta_rule,
    )
    fn = chunk_gated_delta_rule if mode == 'fla_chunk' else fused_recurrent_gated_delta_rule
    return fn(q=q.contiguous(),k=k.contiguous(),v=v.contiguous(),g=g.contiguous(),
              beta=beta.contiguous(),scale=1.0,initial_state=state,
              output_final_state=output_state,state_v_first=False,
              use_qk_l2norm_in_kernel=False,use_beta_sigmoid_in_kernel=False,
              allow_neg_eigval=False)
