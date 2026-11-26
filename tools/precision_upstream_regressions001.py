"""CPU mathematical risk reproducers; never actual Triton/GPU reproduction."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from tools.model_precision001 import imports,metrics,write


def validate_finite_inputs(xs):
    torch=imports()
    for name,x in xs.items():
        if x is not None and not torch.isfinite(x).all():raise ValueError('Nonfinite '+name)
    if (xs['g']>0).any() or ((xs['beta']<0)|(xs['beta']>2)).any():raise ValueError('Gate domain')


def run(output):
    torch=imports();from torch.nn import functional as F
    from genesis.foundation_gdn import scan,triangular_chunk
    soft=[]
    for x in [-10.,-15.,-17.,-20.,-30.]:
        a=torch.tensor(x,dtype=torch.float32);naive=torch.log(1+torch.exp(a));stable=F.softplus(a)
        soft.append(dict(x=x,naive=float(naive),stable=float(stable),FP64=float(F.softplus(a.double())),state_naive_8192=float((-16*naive*8192).exp()),state_stable_8192=float((-16*stable*8192).exp())))
    # -inf cumulative differences are undefined even though recurrence can reset.
    g=torch.tensor([-.1,-float('inf'),-.2]);cum=g.cumsum(0);differences=cum[:,None]-cum[None,:]
    regimes={};t=129;kdim=4
    base=torch.arange(t*2*kdim,dtype=torch.float64).reshape(1,t,2,kdim)
    q=F.normalize((base*.17).sin(),dim=-1);k=F.normalize((base*.11+.3).cos(),dim=-1);v=(base*.13).sin()
    beta=.1+1.8*torch.sigmoid(base[...,0]*.01-.4);h0=torch.ones(1,2,kdim,kdim,dtype=torch.float64)*.1
    for name,decay in [('zero',torch.zeros(1,t,2,dtype=torch.float64)),('weak',torch.full((1,t,2),-1e-5,dtype=torch.float64)),('strong',torch.full((1,t,2),-1.,dtype=torch.float64)),('random_deterministic',-.5*(base[...,0].sin()+1.01))]:
        xs=[a.clone().requires_grad_() for a in (q,k,v,decay,beta,h0)]
        # Strong decay chunks16 avoid an intentionally ill-conditioned oracle ratio over129.
        o,s=scan(*xs);p,u=triangular_chunk(*xs,chunk_size=16)
        ga=torch.autograd.grad(o.square().mean()+s.square().mean(),xs,retain_graph=True)
        gb=torch.autograd.grad(p.square().mean()+u.square().mean(),xs)
        for a,b in [(o,p),(s,u),*zip(ga,gb)]:torch.testing.assert_close(a,b,atol=1e-9,rtol=1e-6)
        # chain dL/dA_log = sum_t (dL/dg_t)*g_t at fixed preactivation
        regimes[name]=dict(output=metrics(o,p),state=metrics(s,u),six_gradients=[metrics(a,b) for a,b in zip(ga,gb)],A_log_chain_max_abs=float(((ga[3]-gb[3])*decay).sum(1).abs().max()),GPU='NOT_TESTED')
    # Cancellation alone is demonstrable; this is NOT chunk_o execution.
    left=torch.tensor([1e8,1.],dtype=torch.float32);right=torch.tensor([1e8,0.],dtype=torch.float32)
    write(output,dict(scope='CPU mathematical reproducers, no official Triton execution',softplus=soft,
        negative_infinity_cumulative_nan=bool(torch.isnan(differences).any()),
        difference_of_sums=dict(FP32=float(left.sum()-right.sum()),FP64=float(left.double().sum()-right.double().sum())),
        regimes=regimes,GPU='NOT_TESTED',initial_state_prevalidation='PROSPECTIVE_ONLY_OLD_ADAPTER_UNCHANGED'))


if __name__=='__main__':run(Path(sys.argv[1]))
