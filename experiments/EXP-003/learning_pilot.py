"""Bounded Q1 pilot. Reuses unchanged model/design; never touches historical runs."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(HERE))
import graph_design as gd
import pilot_metrics as pm

STOP = False


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')
    tmp.replace(path)


def packed(path, value):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_bytes(gzip.compress(json.dumps(value,sort_keys=True,separators=(',',':')).encode(),mtime=0))
    temp.replace(path)


def loadpack(path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def preserve():
    frozen=json.loads((HERE/'PROTECTED.json').read_text())['sha256']
    assert all(sha(ROOT/p)==h for p,h in frozen.items()), 'Historical artifact changed'
    return len(frozen)


def rename(data,kp,vp):
    return gd.relabel_examples(data,kp,vp)


def controls(base, common):
    """ID query-switch and same-query value-change controls; no training examples reused."""
    query,value=[],[]
    for ex in base:
        history,qs=gd.oracle(ex)
        if qs[0]['target']==qs[1]['target']:
            continue
        if len(query)<256:
            other=json.loads(json.dumps(ex))
            for q,k in zip(other['queries'],[qs[1]['key'],qs[0]['key']]):
                q['key']=k
                q['target']=next(v for key,v,_ in reversed(history) if key==k)
                other['tokens'][q['position']]=k
            other['sha256']=gd.digest(other['tokens'])
            pair=f'query:{len(query)//2}'
            query.extend([dict(ex,pair_id=pair),dict(other,pair_id=pair)])
        if len(value)<256:
            q=qs[0]; k=q['key']-3
            alternatives=sorted(v for kk,v in common if kk==k and v!=q['target']-131)
            if alternatives:
                other=json.loads(json.dumps(ex))
                new=131+alternatives[0]
                pos=next(p for key,_,p in history if key==q['key'])
                other['tokens'][pos]=new
                for target in other['queries']:
                    if target['key']==q['key']: target['target']=new
                other['sha256']=gd.digest(other['tokens'])
                pair=f'value:{len(value)//2}'
                value.extend([dict(ex,pair_id=pair),dict(other,pair_id=pair)])
        if len(query)==len(value)==256: break
    for data in (query,value):
        assert len(data)==256
        assert {q['queries'][0]['key'] for q in data}==set(range(3,8))
        for ex in data:gd.oracle(ex)
    return query,value


def prepare(out,cfg):
    out.mkdir(parents=True,exist_ok=False)
    a,b=gd.constructions();common,held=gd.common_support(a,b)
    kp,vp=list(range(5)),list(range(5))
    r=gd.rng(cfg['rename_seed'],'PILOT_WHOLE_REPLICATE');r.shuffle(kp);r.shuffle(vp)
    train=[gd.training_data(s,'train',cfg['train_seed'],cfg['cycles_per_arm']) for s in (a,b)]
    val=[gd.training_data(s,'validation',cfg['exploratory_seed']) for s in (a,b)]
    def common_only(data):
        return [ex for ex in data if all((k-3,v-131) in common for k,v,_ in gd.oracle(ex)[0])]
    qt=common_only(gd.training_data(a,'train',cfg['qualification_seed'],cfg['qualification_cycles']))
    qv=common_only(gd.training_data(a,'validation',cfg['qualification_seed']))
    controlbase=common_only(gd.training_data(a,'validation',cfg['qualification_seed']+1))
    qc,vc=controls(controlbase,common)
    suites=gd.evaluation_data(a,b,cfg['final_seed'])
    for t,v in zip(train,val):gd.assert_no_leakage(t,v,suites)
    gd.assert_matched_frequencies(*train);gd.assert_matched_frequencies(*val)
    for s,t in zip((a,b),train):gd.assert_training_support(s,t)
    assert len(qt)==8576
    collections=train+val+[qt,qv,qc,vc]+list(suites.values())
    # Controls intentionally reuse their two contexts; cross-control overlap is allowed.
    independent=train+val+[qt,qv]+list(suites.values())
    sets=[{ex['sha256'] for ex in d} for d in independent]
    for i,left in enumerate(sets):
        for j,right in enumerate(sets[:i]):
            if i<2 and j<2: continue # cross-arm shared inputs are intentional
            if 2<=i<4 and 2<=j<4:continue # shared validation support
            if i>=6 and j>=6:continue # correlated evaluation controls
            assert not left&right, (i,j,'cross-stage exact input leakage')
    training_hashes=set().union(*sets[:2],sets[4])
    assert not training_hashes&{ex['sha256'] for ex in qc+vc}
    for data in collections:
        for ex in data:pm.parse(ex)
    bundle=dict(train=[rename(d,kp,vp) for d in train],validation=[rename(d,kp,vp) for d in val],
                qualification_train=rename(qt,kp,vp),qualification_validation=rename(qv,kp,vp),
                query_control=rename(qc,kp,vp),value_control=rename(vc,kp,vp),
                specs=[list(gd.relabel_spec(s,kp,vp).edges) for s in (a,b)],
                key_permutation=kp,value_permutation=vp)
    final={name:rename(data,kp,vp) for name,data in suites.items()}
    packed(out/'development.json.gz',bundle);packed(out/'sealed_final.json.gz',final)
    dump(out/'seal.json',dict(status='SEALED_NO_MODEL_EVALUATION',type='procedural',
         development_sha256=sha(out/'development.json.gz'),final_sha256=sha(out/'sealed_final.json.gz'),
         config_sha256=sha(HERE/'configs/q1_pilot_001.json'),key_permutation=kp,value_permutation=vp,
         counts=dict(train_per_arm=len(train[0]),qualification_train=len(qt),qualification_validation=len(qv),
                     **{k:len(v) for k,v in final.items()}),
         seeds={k:v for k,v in cfg.items() if 'seed' in k},oracle_status='PASS',leakage_status='PASS',
         protected_files=preserve()))
    dump(out/'config.json',cfg)


def sync(torch):
    torch.cuda.synchronize()


def check(deadline):
    if STOP or time.monotonic()>=deadline:raise TimeoutError('Bounded worker stop')


def tensors(torch,data,device):
    x=torch.tensor([ex['tokens'] for ex in data],dtype=torch.long,device=device)
    pos=torch.tensor([[q['position'] for q in ex['queries']] for ex in data],device=device)
    y=torch.tensor([[q['target'] for q in ex['queries']] for ex in data],device=device)
    return x,pos,y


def step(torch,model,opt,batch):
    x,pos,y=batch
    opt.zero_grad(set_to_none=True)
    logits,_,_=model(x)
    selected=logits[torch.arange(len(x),device=x.device)[:,None],pos]
    loss=torch.nn.functional.cross_entropy(selected.flatten(0,1),y.flatten())
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return float(loss.detach()),float(norm)


def predict(torch,model,data,device,deadline,partial_path=None):
    model.eval();rows=[]; losses=[]
    try:
        with torch.inference_mode():
            for start in range(0,len(data),64):
                check(deadline)
                batch=data[start:start+64];x,pos,y=tensors(torch,batch,device)
                logits,_,_=model(x)
                selected=logits[torch.arange(len(x),device=device)[:,None],pos]
                if not torch.isfinite(selected).all():raise FloatingPointError('Nonfinite predictions')
                p=selected.argmax(-1).cpu().tolist()
                losses.append((float(torch.nn.functional.cross_entropy(selected.flatten(0,1),y.flatten())),len(batch)))
                rows.extend(dict(sha256=ex['sha256'],predictions=pred) for ex,pred in zip(batch,p,strict=True))
    except BaseException:
        if partial_path is not None:packed(partial_path,dict(status='INCOMPLETE',rows=rows,total_examples=len(data)))
        raise
    model.train()
    return rows,sum(l*n for l,n in losses)/len(data)


def save_checkpoint(torch,path,model,opt,steps,cfg):
    # Serialization includes optimizer state for a faithful partial checkpoint. Never resumed automatically.
    temp=path.with_suffix('.tmp')
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),completed_steps=steps,
                    model_config=cfg['model'],init_seed=cfg['init_seed']),temp)
    temp.replace(path)
    return sha(path)


def worker(out,data_dir,cfg):
    global STOP
    def stop(signum,frame):
        global STOP
        STOP=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    start=float(os.environ['Q1_PARENT_MONOTONIC_START'])
    deadline=start+cfg['work_stop_seconds']
    result=dict(status='INCOMPLETE',design='VERIFIED',baseline='NOT_RUN',topology_effect='INCONCLUSIVE',
                robust_topology_effect='INCONCLUSIVE',next_experiment='NO-GO',steps=[0,0],errors=[])
    models=[];optimizers=[];qmodel=qopt=None; qsteps=0
    import torch
    from genesis.memory_models import MemoryLM,ModelConfig,parameter_count
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    def make():
        torch.manual_seed(cfg['init_seed'])
        m=MemoryLM(ModelConfig(**cfg['model'])).to(cfg['device'])
        assert parameter_count(m)==1101888
        o=torch.optim.AdamW(m.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'],
                           betas=(.9,.999),eps=1e-8,foreach=False)
        return m,o
    try:
        assert torch.cuda.is_available(),'CUDA not available: no CPU training fallback'
        check(deadline);preserve()
        seal=json.loads((data_dir/'seal.json').read_text())
        assert sha(data_dir/'development.json.gz')==seal['development_sha256']
        assert sha(data_dir/'sealed_final.json.gz')==seal['final_sha256']
        assert cfg==json.loads((data_dir/'config.json').read_text())
        bundle=loadpack(data_dir/'development.json.gz')
        props=torch.cuda.get_device_properties(0)
        sources=[HERE/'learning_pilot.py',HERE/'pilot_metrics.py',HERE/'graph_design.py',HERE/'PROTOCOL_FROZEN.md',
                 HERE/'configs/q1_pilot_001.json']+sorted((ROOT/'src/genesis').glob('*.py'))
        for p in sources:
            assert subprocess.check_output(['git','show',f'HEAD:{p.relative_to(ROOT)}'],cwd=ROOT)==p.read_bytes()
        dump(out/'metadata.json',dict(git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              git_dirty=bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip()),
              sources={str(p.relative_to(ROOT)):sha(p) for p in sources},config=cfg,seal=seal,
              environment=dict(python=sys.version,pytorch=str(torch.__version__),cuda=torch.version.cuda,
                               gpu=props.name,vram_bytes=props.total_memory,free_total=list(torch.cuda.mem_get_info()),
                               platform=__import__('platform').platform(),threads=2,precision='FP32',tf32=False,
                               sdpa='math',deterministic=True),command=sys.argv))
        torch.cuda.reset_peak_memory_stats()
        qmodel,qopt=make()
        batch=tensors(torch,bundle['qualification_train'][:16],cfg['device'])
        times=[]
        # Backward only: no optimizer updates, calibration labels are synthetic.
        x,pos,y=batch
        generator=torch.Generator(device=cfg['device']).manual_seed(41081)
        x=torch.randint(0,275,x.shape,generator=generator,device=cfg['device'])
        y=torch.randint(0,275,y.shape,generator=generator,device=cfg['device'])
        for i in range(30):
            check(deadline);qopt.zero_grad(set_to_none=True);sync(torch);t=time.monotonic()
            logits,_,_=qmodel(x)
            loss=torch.nn.functional.cross_entropy(logits[torch.arange(16,device=x.device)[:,None],pos].flatten(0,1),y.flatten())
            loss.backward();sync(torch)
            if i>=10:times.append(time.monotonic()-t)
        p95=sorted(times)[18]
        estimate=(time.monotonic()-start)+cfg['resource_safety_factor']*p95*2336+cfg['resource_fixed_reserve_seconds']
        resource=dict(p95_step_seconds=p95,measured_seconds=times,estimated_total_seconds=estimate,
                      peak_allocated=torch.cuda.max_memory_allocated(),status='PASS' if estimate<cfg['work_stop_seconds'] and torch.cuda.max_memory_allocated()<cfg['allocated_memory_cap_bytes'] else 'NO-GO')
        dump(out/'resource_gate.json',resource)
        if resource['status']!='PASS':
            result['reason']='RESOURCE_GATE';return
        qmodel,qopt=make() # discard calibration gradients/state and restart identical initialization
        qtrain=tensors(torch,bundle['qualification_train'],cfg['device'])
        history=[];qstart=time.monotonic();torch.cuda.reset_peak_memory_stats()
        for s in range(536):
            check(deadline)
            batch=tuple(t[s*16:(s+1)*16] for t in qtrain)
            loss,norm=step(torch,qmodel,qopt,batch);qsteps=s+1
            if qsteps%67==0:
                history.append(dict(step=qsteps,loss=loss,gradient_norm=norm,elapsed=time.monotonic()-qstart))
                dump(out/'qualification_progress.json',history)
        qpred={};qloss={}
        for name,key in [('train','qualification_train'),('validation','qualification_validation'),('query_control','query_control'),('value_control','value_control')]:
            qpred[name],qloss[name]=predict(torch,qmodel,bundle[key],cfg['device'],deadline,out/'interrupted_predictions.json.gz')
        qr=pm.qualification_report(bundle,qpred,cfg)
        qr.update(steps=qsteps,seconds=time.monotonic()-qstart,losses=qloss,
                  peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
                  memory_scope='qualification training plus its evaluations, excludes resource calibration')
        qr['checkpoint_sha256']=save_checkpoint(torch,out/'qualification.pt',qmodel,qopt,qsteps,cfg)
        packed(out/'qualification_predictions.json.gz',qpred);dump(out/'qualification.json',qr)
        result['baseline']=qr['status']
        if qr['status']!='QUALIFIED':
            result['reason']='BASELINE_QUALIFICATION_FAILED';return
        del qtrain,qmodel,qopt;qmodel=qopt=None
        for arm in range(2):
            m,o=make();models.append(m);optimizers.append(o)
        assert all(torch.equal(x,y) for x,y in zip(models[0].state_dict().values(),models[1].state_dict().values(),strict=True))
        init=out/'initialization.pt';torch.save(models[0].state_dict(),init);result['initialization_sha256']=sha(init)
        tensors_train=[tensors(torch,d,cfg['device']) for d in bundle['train']]
        history=[[],[]];train_seconds=[0.,0.];validation_scores=[None,None]
        torch.cuda.reset_peak_memory_stats();mainstart=time.monotonic()
        for s in range(900):
            check(deadline)
            for arm in range(2):
                sync(torch);t=time.monotonic()
                loss,norm=step(torch,models[arm],optimizers[arm],tuple(x[s*16:(s+1)*16] for x in tensors_train[arm]))
                sync(torch);train_seconds[arm]+=time.monotonic()-t;result['steps'][arm]=s+1
                if torch.cuda.max_memory_allocated()>cfg['allocated_memory_cap_bytes']:raise MemoryError('Allocated memory cap exceeded')
                if (s+1)%45==0:history[arm].append(dict(step=s+1,loss=loss,gradient_norm=norm,training_seconds=train_seconds[arm]))
            if (s+1)%45==0:dump(out/'training_progress.json',history)
            if s+1 in (450,900):
                for arm in range(2):
                    rows,loss=predict(torch,models[arm],bundle['validation'][arm],cfg['device'],deadline,out/'interrupted_predictions.json.gz')
                    score=pm.accuracy(bundle['validation'][arm],rows,bundle['train'][arm]);score.update(loss=loss,step=s+1)
                    validation_scores[arm]=score
                    packed(out/f'validation_{arm}_{s+1}.json.gz',rows)
                dump(out/f'validation_{s+1}.json',validation_scores)
        result['training_seconds']=train_seconds;result['main_elapsed_before_final']=time.monotonic()-mainstart
        hashes=[save_checkpoint(torch,out/f'arm_{arm}.pt',m,o,900,cfg) for arm,(m,o) in enumerate(zip(models,optimizers))]
        dump(out/'checkpoint_freeze.json',dict(steps=result['steps'],checkpoint_sha256=hashes,final_test_opened=False))
        if not all(v['accuracy']>=cfg['validation_accuracy_gate'] for v in validation_scores):
            result['reason']='MAIN_ID_GATE_FAILED';return
        check(deadline)
        # The only final-data opening: both fixed checkpoints already on disk and hashed.
        assert sha(data_dir/'sealed_final.json.gz')==seal['final_sha256'], 'Final seal changed'
        suites=loadpack(data_dir/'sealed_final.json.gz')
        dump(out/'final_opening.json',dict(seal_sha256=seal['final_sha256'],checkpoint_sha256=hashes,
                                         elapsed=time.monotonic()-start,status='OPENED_AFTER_CHECKPOINT_FREEZE'))
        allpred=[]
        for arm,m in enumerate(models):
            pred={}
            for name,data in suites.items():
                pred[name],_=predict(torch,m,data,cfg['device'],deadline,out/'interrupted_predictions.json.gz')
                packed(out/f'final_predictions_{arm}.json.gz',pred)
            allpred.append(pred)
        analysis=pm.paired_analysis(suites,allpred,bundle['train'],bundle['specs'],cfg['alpha'],cfg['practical_difference'])
        dump(out/'analysis.json',analysis)
        result.update(status='COMPLETED',topology_effect=analysis['topology_effect'],next_experiment=analysis['next_experiment'])
    except BaseException as exc:
        result['errors'].append(dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
    finally:
        # Never claim complete if SIGTERM arrived or a hard stop was crossed.
        if STOP or time.monotonic()>=deadline:result['status']='INCOMPLETE'
        try:
            if qmodel is not None and qsteps and not (out/'qualification.pt').exists():
                result['qualification_partial_sha256']=save_checkpoint(torch,out/'qualification_partial.pt',qmodel,qopt,qsteps,cfg)
            for i,(m,o) in enumerate(zip(models,optimizers)):
                path=out/f'arm_{i}.pt'
                if not path.exists():save_checkpoint(torch,path,m,o,result['steps'][i],cfg)
            if torch.cuda.is_initialized():
                sync(torch)
                result['peak_allocated']=torch.cuda.max_memory_allocated();result['peak_reserved']=torch.cuda.max_memory_reserved()
                result['memory_scope']='since most recent reset: main training plus evaluation if entered; qualification in qualification.json'
        except BaseException as exc:result['errors'].append(dict(stage='finalization',message=str(exc)))
        if result['status']!='COMPLETED':
            result['topology_effect']='INCONCLUSIVE';result['next_experiment']='NO-GO'
        result['total_worker_elapsed_seconds']=time.monotonic()-start
        result['protected_files']=preserve()
        dump(out/'RESULT.json',result)


def launch(out,data_dir,cfg,stop_override=None,probe=False):
    out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();env=dict(os.environ,Q1_PARENT_MONOTONIC_START=str(start))
    command=[sys.executable,str(Path(__file__).resolve()),'probe' if probe else 'worker','--output',str(out),'--data',str(data_dir)]
    with (out/'stdout.log').open('w') as stdout,(out/'stderr.log').open('w') as stderr:
        proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stdout,stderr=stderr)
        expired=False
        try:code=proc.wait(timeout=cfg['parent_stop_seconds'] if stop_override is None else stop_override)
        except subprocess.TimeoutExpired:
            expired=True;proc.terminate()
            try:code=proc.wait(timeout=max(.01,cfg['total_gpu_wall_cap_seconds']-(time.monotonic()-start)))
            except subprocess.TimeoutExpired:proc.kill();code=proc.wait()
    resultpath=out/'RESULT.json'
    if expired or code!=0 or not resultpath.exists():
        if resultpath.exists():
            original=json.loads(resultpath.read_text());dump(out/'CHILD_RESULT.json',original)
        else:original={}
        dump(resultpath,dict(original,status='INCOMPLETE',watchdog_forced=True,topology_effect='INCONCLUSIVE',next_experiment='NO-GO'))
    dump(out/'WATCHDOG.json',dict(command=command,exit_code=code,expired=expired,wall_seconds=time.monotonic()-start,
                                total_cap_seconds=cfg['total_gpu_wall_cap_seconds']))


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run','worker','probe'])
    p.add_argument('--output',type=Path,required=True);p.add_argument('--data',type=Path)
    args=p.parse_args();cfg=json.loads((HERE/'configs/q1_pilot_001.json').read_text())
    if args.stage=='prepare':prepare(args.output,cfg)
    elif args.stage=='run':launch(args.output,args.data,cfg)
    elif args.stage=='worker':worker(args.output,args.data,cfg)
    else:
        def stopped(signum,frame):
            dump(args.output/'probe_checkpoint.json',dict(marker='SAFE_CPU_PROBE_CHECKPOINT'))
            dump(args.output/'RESULT.json',dict(status='INCOMPLETE',reason='SIGTERM'))
            sys.exit(0)
        signal.signal(signal.SIGTERM,stopped)
        (args.output/'probe_ready').write_text('ready')
        while True:time.sleep(.01)


if __name__=='__main__':main()
