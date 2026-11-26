"""CPU operation-level replay and exact historical full/token reproduction."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from tools.model_precision001 import imports,fixture,metrics,make_model,Recorder,write,sha


def run(output):
    torch=imports();from torch.nn import functional as F
    from genesis.foundation import FoundationConfig,FoundationLM
    from genesis.foundation_model004 import Model004,weight_hash
    from genesis.foundation_gdn import scan
    output.mkdir(exist_ok=False);ids=fixture('exploratory')[:,:-1]
    reproductions=[]
    for cls in [FoundationLM,Model004]:
        torch.manual_seed(40004);m=cls(FoundationConfig.scale_s('B')).eval()
        with torch.no_grad():
            full,_=m(ids);state=None;parts=[]
            for i in range(ids.shape[1]):
                o,state=m(ids[:,i:i+1],state);parts.append(o)
            token=torch.cat(parts,1)
        r=metrics(token,full);r.update(model=cls.__name__,weight_sha256=weight_hash(m))
        assert r['max_abs']==3.7550926208496094e-5 and r['historical_FP32_violations']==36
        reproductions.append(r)
        del m
    rec=Recorder();m=make_model('B',quantized=False,recorder=rec)
    with torch.no_grad():
        full,_=m(ids);a=rec.joined();rec.data={};state=None;parts=[]
        for i in range(ids.shape[1]):
            o,state=m(ids[:,i:i+1],state);parts.append(o)
        token=torch.cat(parts,1);b=rec.joined()
        assert torch.equal(full,full) and metrics(token,full)['max_abs']==reproductions[0]['max_abs']
    ledger=[dict(operation=n,**metrics(b[n],x)) for n,x in a.items()]
    # Same full input removes inherited upstream drift before a local operation.
    block=m.blocks[0].mixer;x=a['blocks.0/mixnorm'];weight=block.q.weight
    with torch.no_grad():
        gemm=F.linear(x,weight);gemv=torch.cat([F.linear(x[:,i:i+1],weight) for i in range(x.shape[1])],1)
        gold=F.linear(x.double(),weight.double()).float()
        explicit=(x[:,:,None,:]*weight[None,None]).sum(-1)
        raw=torch.cat([a['blocks.0.mixer/'+n] for n in ('q','k','v')],-1).transpose(1,2)
        combined=torch.cat((raw.new_zeros(1,1536,3),raw),-1)
        conv=F.conv1d(combined,block.conv_weight,groups=1536)
        sliced=torch.cat([F.conv1d(combined[:,:,i:i+4].contiguous(),block.conv_weight,groups=1536) for i in range(ids.shape[1])],-1)
        cd=F.conv1d(combined.double(),block.conv_weight.double(),groups=1536).float()
        q=a['blocks.0.mixer/q_normalized'];k=a['blocks.0.mixer/k_normalized']
        v=F.silu(conv).transpose(1,2).chunk(3,-1)[2].view(1,9,8,64)
        g=a['blocks.0.mixer/log_alpha'];beta=a['blocks.0.mixer/beta']
        read,state=scan(q,k,v,g,beta);s=None;chunks=[]
        for i in range(9):
            o,s=scan(q[:,i:i+1],k[:,i:i+1],v[:,i:i+1],g[:,i:i+1],beta[:,i:i+1],s);chunks.append(o)
    local=dict(q_GEMV_vs_GEMM=metrics(gemv,gemm),q_GEMM_vs_FP64_rounded=metrics(gemm,gold),q_GEMV_vs_FP64_rounded=metrics(gemv,gold),
               q_explicit_sum_vs_GEMM=metrics(explicit,gemm),q_explicit_sum_vs_FP64_rounded=metrics(explicit,gold),
               conv_windows_vs_full_same_raw=metrics(sliced,conv),conv_full_vs_FP64_rounded=metrics(conv,cd),conv_windows_vs_FP64_rounded=metrics(sliced,cd),
               core_same_qkv_gates_full_vs_tokens=metrics(torch.cat(chunks,1),read),state_same_inputs_full_vs_tokens=metrics(s,state))
    torch.save(dict(full_operations=a,token_operations=b,full_logits=full,token_logits=token),output/'operation_witness.pt')
    del m,a,b,full,token
    control=make_model('B',quantized=False,true_double=True)
    with torch.no_grad():
        o,_=control(ids);parts=[];s=None
        for i in range(9):
            p,s=control(ids[:,i:i+1],s);parts.append(p)
    double=metrics(torch.cat(parts,1),o)
    write(output/'LEDGER.json',dict(reproductions=reproductions,operations=ledger,local_replays=local,
        first_nonzero=next(r for r in ledger if r['max_abs']>0),
        first_significant=next(r for r in ledger if r['max_abs']>1e-6 or r['relative_l2']>1e-6),
        true_double_control=double,FP64_exceptions='Fixed original FP32-derived RoPE coefficients promoted, small positions exactly represented; gates/projections/core/residual allFP64, no TF32 or GPU',
        witness_sha256=sha(output/'operation_witness.pt'),cuda_initialized=torch.cuda.is_initialized()))


if __name__=='__main__':run(Path(sys.argv[1]))
